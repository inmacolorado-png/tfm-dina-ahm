"""
    APLICACIÓN INTERACTIVA STREAMLIT - MOTOR BAYESIANO DINA-AHM (TFM IA ICL)
    -----------------------------------------------------------------------
    Propósito:
        Cuadro de mando interactivo en Streamlit para el diagnóstico cognitivo,
        evaluación predictiva y auditoría de prerrequisitos del TFM.

    Uso:
        streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Importamos las funciones modulares del pipeline del TFM
from utils import find_file, build_q_matrix
from generate_responses_simulation import generate_synthetic_data_byexam
from evaluate_metric_prediction import evaluate_metrics_and_predict
from plot_validation_model import plot_bayesian_validation
from evaluate_inconsistencies import evaluate_logic_inconsistencies
from plot_logic_inconsistencies import plot_inconsistencies_validation
from plot_class_heatmap import plot_heatmap_byclass
from generate_diagnostic_reports import generate_diagnostic_report

# =============================================================================
# CONFIGURACIÓN DE LA PÁGINA
# =============================================================================
st.set_page_config(
    page_title="Motor bayesiano explicable para el diagnóstico de carencias conceptuales en educación universitaria",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo CSS personalizado para marcar la pestaña activa 
st.markdown("""
<style>
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background-color: #e8f4f8 !important;
    color: #1f77b4 !important;
    border-bottom: 3px solid #1f77b4 !important;
    border-radius: 4px 4px 0px 0px;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] p {
    color: #1f77b4 !important;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.title("Motor bayesiano explicable para el diagnóstico de carencias conceptuales en educación universitaria")
st.markdown("""
Esta aplicación permite ejecutar de forma interactiva el pipeline de simulación, inferencia probabilística DINA-AHM,
predicción de carencias y auditoría de prerrequisitos del TFM.
""")

# =============================================================================
# BARRA LATERAL - PARÁMETROS DE CONTROL
# =============================================================================
st.sidebar.header("Configuración del pipeline")

uploaded_file = None
origen_datos = st.sidebar.radio(
    "Origen de los datos:",
    ["Sintético (simulación MIRT)", "Ficheros en disco / Cargar CSV"]
)

if "Sintético" in origen_datos:
    n_students = st.sidebar.number_input("Número de estudiantes (N):", min_value=50, max_value=2000, value=300, step=50)
    seed_val = st.sidebar.number_input("Semilla aleatoria (seed):", min_value=1, max_value=9999, value=2026)
else:
    uploaded_file = st.sidebar.file_uploader("Cargar matriz de respuestas (CSV):", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.info("**Nota:** La aplicación utiliza ejecución en memoria mediante DataFrames para máxima eficiencia.")

# =============================================================================
# INICIALIZA DIRECTORIOS DE TRABAJO
# =============================================================================
# Detecta la carpeta donde reside el script 
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
# Si el script está dentro de 'scripts/', subimos un nivel a la raíz del repositorio
if os.path.basename(SCRIPT_DIR) == 'scripts':
    PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
else:
    PROJECT_ROOT = SCRIPT_DIR
# Directorios principales para las salidas de los módulos
DATASETS_DIR = os.path.join(PROJECT_ROOT, 'datasets')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
# Creación automática de directorios si no existen
os.makedirs(DATASETS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# =============================================================================
# CARGA Y PREPARACIÓN DE DATOS (CACHED)
# =============================================================================
@st.cache_data
def cargar_estructuras_base():
    c_df = pd.read_csv(find_file('concept.csv'), sep=None, engine='python', encoding='latin1')
    q_df = pd.read_csv(find_file('item_dag.csv'), sep=None, engine='python', encoding='utf8')
    try:
        df_q = pd.read_csv(find_file('q_matrix.csv'), index_col=0)
    except FileNotFoundError:
        df_q = build_q_matrix(concepts_input=c_df, items_input=q_df)
    return c_df, q_df, df_q

c_df, q_df, df_q = cargar_estructuras_base()

# =============================================================================
# PESTAÑAS DE LA APLICACIÓN
# =============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "Datos y muestra",
    "Predicción y evaluación",
    "Auditoría de inconsistencias",
    "Panel de diagnóstico docente"
])

# -----------------------------------------------------------------------------
# TAB 1: DATOS Y MUESTRA
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("Generación o carga de datos de examen")
    
    if st.button("Ejecutar / recargar datos"):
        with st.spinner("Procesando matriz de respuestas..."):
            if "Sintético" in origen_datos:
                df_responses, df_alpha, df_q = generate_synthetic_data_byexam(
                    concepts_input=c_df,
                    items_input=q_df,
                    q_matrix_input=df_q,
                    n_students=n_students,
                    seed=seed_val,
                    output_dir=''  # Solo en memoria
                )
                st.session_state['df_responses'] = df_responses
                st.session_state['df_alpha'] = df_alpha
                st.session_state['df_q'] = df_q
                st.success("Datos sintéticos MIRT generados correctamente en memoria.")
            elif uploaded_file is not None:
                df_responses = pd.read_csv(uploaded_file, index_col=0)
                st.session_state['df_responses'] = df_responses
                st.session_state['df_alpha'] = None
                st.session_state['df_q'] = q_df
                st.success("Archivo de respuestas cargado exitosamente.")
            else:
                st.error("Por favor, selecciona un archivo CSV antes de ejecutar la carga.")
    if 'df_responses' in st.session_state:
        df_resp = st.session_state['df_responses']
        col1, col2, col3 = st.columns(3)
        col1.metric("Estudiantes (N)", df_resp.shape[0])
        col2.metric("Ítems evaluativos", df_resp.shape[1])
        col3.metric("Conceptos latentes", len(c_df))

        st.markdown("**Vista previa de la matriz de respuestas manifiestas ($X$):**")
        st.dataframe(df_resp.head(10), use_container_width=True)
    else:
        st.info("Presiona 'Ejecutar / recargar datos' para iniciar la muestra.")


# -----------------------------------------------------------------------------
# TAB 2: PREDICCIÓN Y EVALUACIÓN
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("Predicción de carencias y evaluación del modelo (outer loop / inner loop)")
    st.markdown("Compara la capacidad predictiva del **Modelo DINA-AHM propuesto** frente a los 3 baselines de referencia (**dificultad empírica del ítem, TRI Rasch 1PL y DINA sin DAG**) en sondas $M=3, 5, 10$.")

    if 'df_responses' in st.session_state:
        if st.button("Ejecutar validación"):
            with st.spinner("Instanciando redes bayesianas y calculando métricas (aprox. 1,5 min para N=300 estudiantes)..."):
                res_df, df_pDAG_c, df_pDAG_b, df_pNoDAG_c, df_pNoDAG_b, res_alpha_df = evaluate_metrics_and_predict(
                    concepts_input=c_df,
                    items_input=q_df,
                    responses_input=st.session_state['df_responses'],
                    alpha_input=st.session_state["df_alpha"],
                    output_csv=os.path.join(RESULTS_DIR, 'resultados_validacion_completa.csv'),   
                    output_alpha_csv=os.path.join(RESULTS_DIR, "resultados_recuperacion_alpha.csv"),                  
                )
                st.session_state['res_df'] = res_df
                st.session_state['df_pDAG_c'] = df_pDAG_c
                st.session_state['df_pDAG_b'] = df_pDAG_b
                st.session_state['df_pNoDAG_c'] = df_pNoDAG_c
                st.session_state['df_pNoDAG_b'] = df_pNoDAG_b
                st.session_state["res_alpha_df"] = res_alpha_df
                img_target = os.path.join(RESULTS_DIR, 'grafico_validacion_baselines.png')
                img_path = plot_bayesian_validation(res_val_input=res_df, res_alpha_input=res_alpha_df, output_png=img_target)  
                st.session_state['img_val_path'] = img_path

        if 'res_df' in st.session_state:
            st.markdown("**Tabla resumen de métricas de evaluación:**")
            st.dataframe(st.session_state['res_df'], use_container_width=True)
            
            st.markdown("---")
            st.markdown("**Gráfico comparativo de evaluación predictiva:**")
            img_path = st.session_state.get('img_val_path', os.path.join(RESULTS_DIR, 'grafico_validacion_baselines.png'))
            if os.path.exists(str(img_path)):
                st.image(str(img_path), use_container_width=True)
    else:
        st.warning("Primero genera o carga los datos en la pestaña 'Datos y muestra'.")

# -----------------------------------------------------------------------------
# TAB 3: AUDITORÍA DE INCONSISTENCIAS LÓGICAS 
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("Coherencia pedagógica e inconsistencias de prerrequisito")
    st.markdown("Evalúa la reducción de **inconsistencias lógicas** en las predicciones.")

    if "df_pDAG_b" in st.session_state and "df_pNoDAG_b" in st.session_state:
        if st.button("Ejecutar evaluación de inconsistencias"):
            with st.spinner("Verificando parejas de prerrequisitos (padre -> hijo)..."):
                gt_data = st.session_state.get("df_alpha", None)
                df_inc = evaluate_logic_inconsistencies(
                    concepts_input=c_df,
                    file_gt=gt_data,
                    pred_dag_input=st.session_state["df_pDAG_b"],
                    pred_nodag_input=st.session_state["df_pNoDAG_b"],
                    output_csv=os.path.join(RESULTS_DIR, "resultados_inconsistencias_prerrequisitos.csv"),
                )
                st.session_state["df_inc"] = df_inc

                img_target = os.path.join(RESULTS_DIR, "grafico_inconsistencias_prerrequisitos.png")
                img_inc_path = plot_inconsistencies_validation(inconsistencies_input=df_inc, output_png=img_target)
                st.session_state["img_inc_path"] = img_inc_path

        if "df_inc" in st.session_state:
            st.markdown("**Resultados de coherencia estructural:**")
            st.dataframe(st.session_state["df_inc"], use_container_width=True)

            st.markdown("---")
            st.markdown("**Gráfico de inconsistencias de prerrequisitos:**")

            img_path = st.session_state.get(
                "img_inc_path",
                os.path.join(RESULTS_DIR, "grafico_inconsistencias_prerrequisitos.png"),
            )
            if os.path.exists(str(img_path)):
                st.image(str(img_path), use_container_width=True)
    else:
        st.warning("Ejecuta primero la evaluación en la pestaña 'Predicción y evaluación' para obtener las predicciones.")

# -----------------------------------------------------------------------------
# TAB 4: DIAGNÓSTICO DOCENTE (GRUPO Y ALUMNO)
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("Herramientas de diagnóstico y toma de decisiones docentes")

    # A. Catálogo de conceptos del temario (Nombre y Descripción)
    with st.expander("Ver catálogo completo de conceptos del temario (nombres y descripciones)", expanded=False):
        cols_cat = [c for c in ['concept_cod', 'concept_name', 'concept_desc', 'level_name'] if c in c_df.columns]
        st.dataframe(c_df[cols_cat], use_container_width=True)

    if 'df_pDAG_c' in st.session_state:
        st.markdown("### A. Mapa de calor del grupo-clase")
        st.caption("Nota: Si has modificado la muestra de datos o ejecutado un nuevo análisis, pulsa en 'Generar mapa de calor grupal' para actualizar el gráfico.")
        if st.button("Generar mapa de calor grupal"):
            with st.spinner("Ordenando matriz por secuencia curricular y rendimiento..."):
                img_heatmap_target = os.path.join(RESULTS_DIR, 'heatmap_grupo_clase.png')
                img_heatmap = plot_heatmap_byclass(
                    pred_dag_input=st.session_state['df_pDAG_b'],
                    concepts_input=c_df,
                    output_png=img_heatmap_target,
                    show_plot=False
                )
                st.session_state['img_heatmap'] = img_heatmap

        img_hm = st.session_state.get('img_heatmap', os.path.join(RESULTS_DIR, 'heatmap_grupo_clase.png'))
        if os.path.exists(str(img_hm)):
            st.image(str(img_hm), use_container_width=True)

        st.markdown("---")
        st.markdown("### B. Informe diagnóstico individual")
        
        df_informe = generate_diagnostic_report(
            pred_dag_input=st.session_state['df_pDAG_c'],
            concepts_input=c_df,
            output_csv=os.path.join(RESULTS_DIR, 'informe_diagnostico_xestudiante.csv')
        )
        # Ordenamos la tabla de informe por identificador de estudiante para evitar desorden
        df_informe = df_informe.sort_index()
        st.dataframe(df_informe, use_container_width=True)

        st.markdown("### C. Trazabilidad cognitiva por estudiante")
        estudiante_sel = st.selectbox("Seleccionar estudiante:", df_informe.index.tolist())

        if estudiante_sel:
            if "concept_cod" in c_df.columns:
                concepts_list = c_df["concept_cod"].astype(str).tolist()
            else:
                concepts_list = [f"c{i:02d}" for i in range(1, 14)]
            available_c = [c for c in concepts_list if c in df_informe.columns]
            traza = df_informe.loc[estudiante_sel, available_c]

            fig, ax = plt.subplots(figsize=(10, 4.2))
            ax.plot(available_c, traza.values, marker="o", color="#1f77b4", linewidth=2.5, label="Probabilidad posterior $P(c_k=1)$")
            
            # Líneas de referencia
            ax.axhline(0.75, color="green", linestyle="--", alpha=0.7, label="Consolidado (0.75)")
            ax.axhline(0.40, color="red", linestyle="--", alpha=0.7, label="Laguna crítica (0.40)")

            ax.set_title(f"Perfil cognitivo a posteriori - {estudiante_sel}", fontsize=12, fontweight="bold")
            ax.set_xlabel("Conceptos (c01-c13)", fontweight="bold")
            ax.set_ylabel("Probabilidad P(c_k = 1)", fontweight="bold")
            ax.set_ylim(-0.02, 1.08)
            ax.legend(loc="upper right", frameon=True)
            ax.grid(True, linestyle="--", alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig)

            # Mostrar leyenda expandida con los nombres de conceptos de la traza del alumno seleccionado
            with st.expander(f"Detalle de conceptos para {estudiante_sel}", expanded=False):
                df_detail = pd.DataFrame({
                    'Código': available_c,
                    'Probabilidad P(c_k=1)': traza.values,
                    'Estado': ['Consolidado' if v >= 0.75 else ('Laguna crítica' if v <= 0.40 else 'En desarrollo') for v in traza.values]
                })
                if 'concept_cod' in c_df.columns and 'concept_name' in c_df.columns:
                    dict_names = dict(zip(c_df['concept_cod'].astype(str), c_df['concept_name']))
                    df_detail['Nombre del concepto'] = df_detail['Código'].map(dict_names)
                    cols_show = ['Código', 'Nombre del concepto', 'Probabilidad P(c_k=1)', 'Estado']
                    df_detail = df_detail[cols_show]
                st.dataframe(df_detail, use_container_width=True)
    else:
        st.warning("Ejecuta la evaluación en la pestaña 'Predicción y evaluación' para habilitar las herramientas docentes.")
