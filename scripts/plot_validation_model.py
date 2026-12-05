"""
    EVALUACIÓN GRÁFICA DEL RENDIMIENTO PREDICTIVO (TFM IA ICL)
    -------------------------------------------------------------------
    Propósito:
        Generar figuras de alta resolución (300 DPI PNG) para la evaluación
         comparativa del motor DINA-AHM frente a las tres líneas base.
    Comportamiento gráfico adaptativo:
        - Modo 2x2 (Compuesto completo - Datos sintéticos con Ground Truth alpha):
            * Fila 1 (A y B): Brier Score y AUC-ROC en la predicción de ítems manifiestos X (sondas M=3, 5, 10).
            * Fila 2 (C y D): Brier Score y AUC-ROC en la recuperación del perfil latente de competencias α.
        - Modo 1x2 (Simplificado - Datos reales o sin alpha):
            * Fila única (A y B): Brier Score y AUC-ROC en la predicción de ítems manifiestos X.

    Criterios de diseño:
        - Leyenda única unificada al centro superior (`fig.legend`, 4 columnas).
        - Anotaciones numéricas exactas en tres decimales (`.3f`) centradas sobre cada barra.
        - Limpieza automática de leyendas locales redundantes para evitar superposiciones.
        - Margen vertical superior dinámico (`ylim * 1.12`) para proteger las etiquetas.
        - Cierre explicito de la figura (`plt.close(fig)`) para optimización de memoria.
"""
# Inicialización e importación de librerías
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Importamos las funciones auxiliares
from utils import find_file
   
# Función de generación de gráficos de validación a partir de las métricas ya calculadas
def plot_bayesian_validation(
    res_val_input: str | pd.DataFrame = 'resultados_validacion_completa.csv',
    res_alpha_input: str | pd.DataFrame | None = 'resultados_recuperacion_alpha.csv',                     
    output_png: str = "grafico_validacion_baselines.png") -> str:
    """
    Genera y guarda el gráfico comparativo de barras de evaluación predictiva.

    Acepta tanto la ruta al CSV de resultados exportados por `evaluate_metrics_and_predict`
    como un DataFrame ya cargado en memoria. 
    Genera un gráfico compuesto (1x2 si no hay res_alpha_input, o 2x2 si se incluye res_alpha_input)
    para evaluar la predicción en ítems y la recuperación diagnóstica latente.

    Args:
        res_val_input (str | pd.DataFrame, optional): Ruta al archivo CSV con los resultados
            de la validación o DataFrame precargado. Defaults to 'resultados_validacion_completa.csv'.
        output_png (str, optional): Nombre del archivo de salida PNG de alta resolución.
            Defaults to 'grafico_validacion_baselines.png'.
        res_alpha_input (Union[str, pd.DataFrame, None], optional): Ruta al CSV, DataFrame precargado
            o None con los resultados de recuperación en el espacio latente (α). If None o inaccesible,
            se genera la figura simplificada 1x2. Defaults to 'resultados_recuperacion_alpha.csv'.

    Returns:
        str: Ruta al archivo PNG generado.

    Raises:
        FileNotFoundError: Si el archivo de entrada 'res_val_input' no se encuentra en disco.
    Notes:
        - En los paneles latentes (C y D), las líneas base TRI y Dificultad Ítem se excluyen de la visualización
          al registrar 'N/A' (no estiman competencias). Se añade una nota aclaratoria al pie del gráfico.
        - La función invoca 'plt.close(fig)' al finalizar para liberar memoria en ejecuciones repetidas
          o entornos web interactivos (Streamlit).
    Example:
        >>> from plot_validation_model import plot_bayesian_validation
        >>> ruta_imagen = plot_bayesian_validation()
        >>> print(ruta_imagen)
        'grafico_validacion_baselines.png'
    """
    #  Acepta un nombre de fichero para abrir o un dataframe pre-cargado del pipeline
    #    Si es texto, busca y lee; si ya es DataFrame, lo usa directo
    if isinstance(res_val_input, pd.DataFrame):
        df_res = res_val_input
    else:
        df_res = pd.read_csv(find_file(res_val_input), sep=None, engine='python', encoding='utf-8')
    # Limpieza de encabezados de columnas (eliminación de caracteres especiales/flechas)
    df_res.columns = [str(c).replace(' ↓', '').replace(' ↑', '').strip() for c in df_res.columns]

    # Carga opcional de datos latentes (alpha)
    df_alpha_res = None
    if isinstance(res_alpha_input, pd.DataFrame):
        df_alpha_res = res_alpha_input
    elif res_alpha_input:
        try:
            df_alpha_res = pd.read_csv(find_file(res_alpha_input))
            df_alpha_res.columns = [str(c).replace(' ↓', '').replace(' ↑', '').strip() for c in df_alpha_res.columns]
        except Exception:
            df_alpha_res = None

    # Configuración de los gráficos
    sns.set_theme(style="whitegrid", palette="muted", font_scale=1.0)
    palette_colors = {
        'DINA-AHM (propuesto)': '#1f77b4',
        'Baseline 3 (DINA sin DAG)': '#ff7f0e',
        'Baseline 2 (TRI Rasch 1PL)': '#2ca02c',
        'Baseline 1 (Dificultad Ítem)': '#d62728'
    }

    # Si tenemos datos de alpha, creamos figura 2x2; si no, 1x2
    if df_alpha_res is not None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        ax_a, ax_b = axes[0, 0], axes[0, 1]
        ax_c, ax_d = axes[1, 0], axes[1, 1]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        ax_a, ax_b = axes[0], axes[1]

    # -------------------------------------------------------------------------
    # FILA 1: PREDICCIÓN A NIVEL MANIFIESTO (ÍTEMS X)
    # -------------------------------------------------------------------------
    # Subplot A: Brier Score (X)
    sns.barplot(data=df_res, x='Sonda (M)', y='Brier Score', hue='Modelo', palette=palette_colors, ax=ax_a)
    ax_a.set_title("A. Calibración en ítems ocultos (X): Brier Score", fontsize=11, fontweight='bold')
    ax_a.set_xlabel("Longitud de sonda observada (M)", fontweight='bold')
    ax_a.set_ylabel("Brier Score", fontweight='bold')
    ax_a.legend(title="Modelo", fontsize=8, title_fontsize=9)

    # Subplot B: AUC-ROC (X)
    sns.barplot(data=df_res, x='Sonda (M)', y='AUC-ROC', hue='Modelo', palette=palette_colors, ax=ax_b)
    ax_b.set_title("B. Discriminación en ítems ocultos (X): AUC-ROC", fontsize=11, fontweight='bold')
    ax_b.set_xlabel("Longitud de sonda observada (M)", fontweight='bold')
    ax_b.set_ylabel("AUC-ROC", fontweight='bold')
    ax_b.legend(title="Modelo", fontsize=8, title_fontsize=9)

    # -------------------------------------------------------------------------
    # FILA 2: RECUPERACIÓN DEL PERFIL LATENTE DE COMPETENCIAS (ALPHA)
    # -------------------------------------------------------------------------
    if df_alpha_res is not None:
        df_alpha_clean = df_alpha_res[df_alpha_res['Brier Score'] != 'N/A'].copy()
        df_alpha_clean['Brier Score'] = pd.to_numeric(df_alpha_clean['Brier Score'])
        df_alpha_clean['AUC-ROC'] = pd.to_numeric(df_alpha_clean['AUC-ROC'])

        # Subplot C: Brier Score latente (α)
        sns.barplot(data=df_alpha_clean, x='Evaluación', y='Brier Score', hue='Modelo', palette=palette_colors, width=0.35, gap=0.15, ax=ax_c)
        ax_c.set_title("C. Calibración latente (recuperación de α): Brier Score", fontsize=11, fontweight='bold')
        ax_c.set_xlabel("Espacio latente de conceptos", fontweight='bold')
        ax_c.set_ylabel("Brier Score (α)", fontweight='bold')
        ax_c.text(0.5, -0.20, "*Nota: TRI Rasch 1PL y Dificultad Ítem no estiman variables latentes de conceptos y se omiten en C y D.", 
                  transform=ax_c.transAxes, ha='center', fontsize=10, fontstyle='italic')

        # Subplot D: AUC-ROC latente (α)
        sns.barplot(data=df_alpha_clean, x='Evaluación', y='AUC-ROC', hue='Modelo', palette=palette_colors, width=0.35, gap=0.15, ax=ax_d)
        ax_d.set_title("D. Discriminación latente (recuperación de α): AUC-ROC", fontsize=11, fontweight='bold')
        ax_d.set_xlabel("Espacio latente de conceptos", fontweight='bold')
        ax_d.set_ylabel("AUC-ROC (α)", fontweight='bold')
  
    # -------------------------------------------------------------------------
    # ANOTACIONES NUMÉRICAS SOBRE CADA BARRA (.3f)
    # -------------------------------------------------------------------------
    all_axes = axes.flatten() if isinstance(axes, np.ndarray) else [ax_a, ax_b]
    for ax in all_axes:
        # Anotación sobre cada barra
        for p in ax.patches:
            height = p.get_height()
            if not np.isnan(height) and height > 0:
                ax.annotate(
                    f'{height:.3f}',
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='bottom',
                    fontsize=8.0, fontweight='bold',
                    xytext=(0, 2), textcoords='offset points'
                )
        # Margen vertical superior
        y_max = ax.get_ylim()[1]
        ax.set_ylim(0, y_max * 1.12)
        
        # Eliminación de leyendas individuales para dejar espacio visual
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    # Leyenda común exterior superior
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=True, fontsize=10.5)

    plt.suptitle('Evaluación comparativa del motor DINA-AHM frente a baselines', fontsize=14, fontweight='bold', y=1.07)
  
    plt.tight_layout()
    # Guardar la imagen directamente en alta resolución
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f" Gráfico de validación guardado en: {output_png}")

    return output_png

if __name__ == '__main__':
    plot_bayesian_validation()