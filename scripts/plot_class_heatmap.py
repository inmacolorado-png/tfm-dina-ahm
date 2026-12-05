"""
    MAPA DE CALOR DEL GRUPO-CLASE Y DETECCIÓN DE CUELLOS DE BOTELLA (TFM IA ICL)
    -------------------------------------------------------------------------
    Propósito:
        Generar una matriz agregada visual (Estudiantes x Conceptos) en alta resolución (300 DPI).
        Conserva la secuencia pedagógica natural del temario (c01 a c13) en el eje X, 
        mientras ordena a los estudiantes en el eje Y por su nivel de dominio global
        para detectar cuellos de botella grupales y planificar intervenciones docentes.

    Carácterísticas de la representación:
        - Eje X: Conceptos latentes ordenados por secuencia curricular (c01 - c13).
        - Eje Y: Estudiantes ordenados de mayor a menor probabilidad media de dominio.
        - Mapa de color: Gradiente 'Blues' (0 = Laguna/Incertidumbre, 1 = Dominio consolidado).
"""
# Inicialización e importación de librerías
import os
from typing import Union, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Importamos las funciones auxiliares
from utils import find_file

# Función de generación del mapa de calor del grupo de clase a partir de perfiles ya calculados
def plot_heatmap_byclass(pred_dag_input: Union[str, pd.DataFrame] = "pred_perfiles_dag_binario.csv",
    concepts_input: Optional[Union[str, pd.DataFrame]] = "concept.csv",
    output_png: str = "heatmap_grupo_clase.png", show_plot=False 
) -> str:
    """
    Genera y exporta el mapa de calor del grupo-clase ordenado por rendimiento acumulado.

    Args:
        pred_dag_input (str | pd.DataFrame, optional): Ruta o DataFrame con los perfiles
            binarios o continuos del modelo DAG. Defaults to "pred_perfiles_dag_binario.csv".
        concepts_input (str | pd.DataFrame, optional): Ruta o DataFrame con la estructura de conceptos
            para validar el catálogo c01-c13. Defaults to "concept.csv".
        output_png (str, optional): Nombre del archivo de imagen PNG de salida en alta resolución.
            Defaults to "heatmap_grupo_clase.png".

    Returns:
        str: Ruta física al archivo PNG generado.

    Raises:
        FileNotFoundError: Si los archivos CSV especificados no existen.

    Example:
        >>> from plot_class_heatmap import plot_heatmap_byclass
        >>> ruta_mapa = plot_heatmap_byclass()
        >>> print(ruta_mapa)
        'heatmap_grupo_clase.png'
    """
    # Cargamos los perfiles predichos con DAG (indexados por ID de estudiante)
    if isinstance(pred_dag_input, pd.DataFrame):
        df_preds = pred_dag_input.copy()
    else:
        df_preds = pd.read_csv(find_file(pred_dag_input), sep=None, engine='python', encoding='utf8', index_col=0)    

  # Identificación del catálogo de conceptos
    if concepts_input is not None:
        if isinstance(concepts_input, pd.DataFrame):
            c_df = concepts_input
        else:
            try:
                c_df = pd.read_csv(find_file(concepts_input), sep=None, engine='python', encoding='latin1')
            except FileNotFoundError:
                c_df = None
    else:
        c_df = None

    if c_df is not None:
        possible_cols = ['concept_id', 'id', 'concept_cod', 'concept']
        col_name = next((col for col in possible_cols if col in c_df.columns), c_df.columns[0])
        concepts = c_df[col_name].astype(str).values.tolist()
        available_concepts = [c for c in concepts if c in df_preds.columns]
    else:
        # Si no se dispone de c_df, se filtran directamente las columnas c01, c02, ..., c13 presentes
        available_concepts = [col for col in df_preds.columns if col.startswith('c')]

    # Ordenamos los conceptos por su media de acierto de menor a mayor para identificar el más difícil
    concept_means = df_preds[available_concepts].mean().sort_values(ascending=True)
    bottleneck_concept = concept_means.index[0]
    bottleneck_mean = concept_means.iloc[0]

    # ORDENACIÓN DE FILAS (Estudiantes de mayor a menor dominio global)
    df_preds["Promedio_Global"] = df_preds[available_concepts].mean(axis=1)
    df_preds_sorted = df_preds.sort_values(by="Promedio_Global", ascending=False)

    # Preparamos la matriz manteniendo el orden secuencial natural en el Eje X (c01 a c13)
    matrix_to_plot = df_preds_sorted[available_concepts]

    # Configuramos el estilo estético
    plt.figure(figsize=(12, 8))
    sns.set_theme(style="white")

   # Mapa de calor (cmap 'Blues': 0 = No dominado [claro], 1 = Dominado [oscuro])
    ax = sns.heatmap(
        matrix_to_plot,
        cmap="Blues",
        cbar_kws={"label": "Probabilidad de dominio (0-1)"},
        linewidths=0.1,
        linecolor="white",
        vmin=0,
        vmax=1,
    )

    plt.title(
        "Mapa de calor del grupo-clase (orden secuencial del temario)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel(
        "Conceptos del temario (secuencia lógica: c01 - c13)", 
        fontsize=11, 
        fontweight="bold", 
        labelpad=10
    )
    plt.ylabel(
        f"Estudiantes ordenados (N = {len(df_preds_sorted)}, de mayor a menor dominio global)",
        fontsize=11,
        fontweight="bold",
        labelpad=10,
    )

    # Rotación de etiquetas para mayor legibilidad
    plt.xticks(rotation=0, fontweight="bold")
    plt.yticks([], [])  # Ocultamos ticks de ID de estudiantes para mantener limpieza visual

    plt.tight_layout()

    # Guardado en alta resolución
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Mapa de calor secuencial generado con éxito en '{output_png}'")
    print(f"Concepto cuello de botella (más difícil de la clase): {bottleneck_concept} (Acierto medio: {bottleneck_mean:.2f})")

    return output_png
    
if __name__ == "__main__":
    plot_heatmap_byclass(show_plot=True)