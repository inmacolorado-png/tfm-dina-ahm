"""
    EVALUACIÓN GRÁFICA DE COHERENCIA PEDAGÓGICA E INCONSISTENCIAS (TFM IA ICL)
    ---------------------------------------------------------------------------
    Propósito:
        Generar una figura de alta resolución (300 DPI PNG) que compara la coherencia
        pedagógica del diagnóstico entre el Ground Truth, el Modelo DAG propuesto y el Baseline 3 (sin DAG).

    Estructura de la figura (1x2 formato APA):
        - Panel A: Porcentaje (recuento n) de estudiantes con perfiles incoherentes (violación de, al menos, un prerrequisito).
        - Panel B: Inconsistencias lógicas totales (promedio M por estudiante).
"""
# Inicialización e importación de librerías
import os
import matplotlib.pyplot as plt
from typing import Union
import numpy as np
import pandas as pd
import seaborn as sns

# Importamos las funciones auxiliares
from utils import find_file

# Función para graficas las inconsistencias detectadas y previamente guardadas 
def plot_inconsistencies_validation(
    inconsistencies_input: Union[str, pd.DataFrame] = 'resultados_inconsistencias_prerrequisitos.csv',
    output_png: str = 'grafico_inconsistencias_prerrequisitos.png'
) -> str:
    """
    Genera y exporta el gráfico de barras comparativo de inconsistencias lógicas.

    Acepta tanto la ruta al archivo CSV exportado por `evaluate_logic_inconsistencies`
    como un DataFrame precargado en memoria. Genera un gráfico compuesto de 2 paneles (1x2)
    con anotaciones porcentuales y absolutas sobre las barras.

    Args:
        inconsistencies_input (str | pd.DataFrame, optional): Ruta al archivo CSV con las
            inconsistencias o DataFrame precargado. Defaults to 'resultados_inconsistencias_prerrequisitos.csv'.
        output_png (str, optional): Nombre del archivo PNG de salida en alta resolución.
            Defaults to 'grafico_inconsistencias_prerrequisitos.png'.

    Returns:
        str: Ruta física al archivo PNG generado.

    Raises:
        FileNotFoundError: Si el archivo CSV de entrada no se encuentra mediante `find_file`.

    Example:
        >>> from plot_logic_inconsistencies import plot_inconsistencies_validation
        >>> ruta_imagen = plot_inconsistencies_validation()
        >>> print(ruta_imagen)
    """
    # Carga de datos flexible (archivo CSV o DataFrame en memoria)
    if isinstance(inconsistencies_input, pd.DataFrame):
        df_res = inconsistencies_input
    else:
        df_res = pd.read_csv(find_file(inconsistencies_input), sep=None, engine='python', encoding='utf-8')

    # Limpieza de caracteres especiales en encabezados
    df_res.columns = [str(c).replace(' ↓', '').replace(' ↑', '').strip() for c in df_res.columns]
    # Mapeo de nombres de columna
    pct_col = next((c for c in ['Inconsistentes (%)', 'Incoherentes (%)'] if c in df_res.columns), df_res.columns[0])
    tot_col = next((c for c in ['Total inconsistencias'] if c in df_res.columns), df_res.columns[0])
    n_inc_col = next((c for c in ['Estudiantes inconsistentes (n)'] if c in df_res.columns), None)
    inc_est_col = next((c for c in ['Inconsistencias por estudiante'] if c in df_res.columns), None)
    n_sample_col = next((c for c in ['Muestra (N)'] if c in df_res.columns), None)
    # Limpieza de valores porcentuales para representación numérica (ej. "17.67%" a 17.67)
    df_res["Inconsistentes_Num"] = (
        df_res[pct_col]
        .astype(str)
        .str.replace("%", "", regex=False)
        .replace("N/A", np.nan)
        .astype(float)
    )
    # Conversión numérica (si hay N/A se pasan a NaN)
    df_res["Total_inconsistencias_Num"] = pd.to_numeric(df_res[tot_col], errors="coerce")
    
    df_res["Estudiantes_Inc_n"] = pd.to_numeric(df_res[n_inc_col], errors="coerce") if n_inc_col else np.nan
    df_res["Inc_por_Est"] = pd.to_numeric(df_res[inc_est_col], errors="coerce") if inc_est_col else np.nan

    # Extracción del tamaño muestral N 
    x_axis_title = "Modelo evaluado"
    if n_sample_col and not df_res[n_sample_col].dropna().empty:
        val = df_res[n_sample_col].dropna().iloc[0]
        if pd.notna(val) and str(val).strip().upper() != "N/A":
            try:
                x_axis_title = f"Modelo evaluado (muestra de prueba N = {int(float(val))})"
            except (ValueError, TypeError):
                pass
    # Configuramos el estilo en Seaborn
    sns_palette = {
        "Ground Truth (Perfiles reales)": "#7f7f7f",  # Gris neutro
        "DINA-AHM (propuesto)": "#1f77b4",  # Azul principal
        "Baseline 3 (DINA sin DAG)": "#ff7f0e",  # Naranja destacado
        "Baseline 2 (TRI Rasch 1PL)": "#2ca02c",  # Verde (N/A)
        "Baseline 1 (Dificultad Ítem)": "#d62728",  # Rojo (N/A)
    }

    sns.set_theme(style="whitegrid", palette="muted")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # Panel A: Porcentaje de estudiantes inconsistentes
    ax1 = axes[0]
    sns.barplot(
        data=df_res,
        x="Modelo",
        y="Inconsistentes_Num",
        hue="Modelo",
        legend=False,
        ax=ax1,
        palette=sns_palette,
        edgecolor="black",
        linewidth=0.8,
        width=0.45
    )
    ax1.set_title("A. Estudiantes con perfiles inconsistentes", fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_xlabel(x_axis_title, fontweight="bold", labelpad=8)
    ax1.set_ylabel("Estudiantes inconsistentes (%)", fontweight="bold")
    ax1.tick_params(axis="x", rotation=10)

    # Anotaciones numéricas tipo APA: porcentaje (recuento absoluto n)
    for idx, p in enumerate(ax1.patches):
        height = p.get_height()
        if not np.isnan(height) and height > 0:
            n_inc = df_res.iloc[idx]["Estudiantes_Inc_n"]
            annot_text = f"{height:.2f}% ({int(n_inc)})" if pd.notna(n_inc) else f"{height:.2f}%"
            ax1.annotate(
                annot_text,
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                xytext=(0, 3),
                textcoords="offset points",
            )
    y1_max = ax1.get_ylim()[1]
    ax1.set_ylim(0, y1_max * 1.15)

    # Panel B: Total de inconsistencias de prerrequisitos (promedio por estudiante)
    ax2 = axes[1]
    sns.barplot(
        data=df_res,
        x="Modelo",
        y="Total_inconsistencias_Num",
        hue="Modelo",
        legend=False,
        ax=ax2,
        palette=sns_palette,
        edgecolor="black",
        linewidth=0.8,
        width=0.45
    )
    ax2.set_title("B. Inconsistencias lógicas de prerrequisito", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_xlabel(x_axis_title, fontweight="bold", labelpad=8)
    ax2.set_ylabel("Recuento de inconsistencias", fontweight="bold")
    ax2.tick_params(axis="x", rotation=10)

    # Anotaciones numéricas tipo APA: total acumulado (promedio por estudiante)
    for idx, p in enumerate(ax2.patches):
        height = p.get_height()
        if not np.isnan(height) and height > 0:
            inc_est = df_res.iloc[idx]["Inc_por_Est"]
            annot_text = f"{int(height)} ({inc_est:.2f})" if pd.notna(inc_est) else f"{int(height)}"
            ax2.annotate(
                annot_text,
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                xytext=(0, 3),
                textcoords="offset points",
            )
    y2_max = ax2.get_ylim()[1]
    ax2.set_ylim(0, y2_max * 1.15)

    plt.suptitle("Evaluación de coherencia pedagógica e inconsistencias lógicas de prerrequisito", fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    # Guardamos la imagen
    plt.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Gráfico de inconsistencias generado en {output_png}")
    return output_png
    
if __name__ == "__main__":
  plot_inconsistencies_validation()