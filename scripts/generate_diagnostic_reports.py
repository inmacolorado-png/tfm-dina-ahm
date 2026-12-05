"""
    GENERATE DIAGNOSTIC REPORT (TFM IA ICL)
    -------------------------------------------------------------------
    Propósito:
        Consumir los perfiles de dominio predichos por el modelo DAG (pred_perfiles_dag.csv)
        y generar un informe diagnóstico en formato ancho (wide format), donde cada 
        concepto (c01-c13) mantiene su propia columna con la probabilidad a posteriori, 
        facilitando la trazabilidad cognitiva individual y la posterior generación de gráficos.
"""
# Inicialización e importación de librerías
import os
from typing import Union, Optional
import numpy as np
import pandas as pd

# Importamos la función auxiliar de búsqueda de ficheros
from utils import find_file

def generate_diagnostic_report(
pred_dag_input: Union[str, pd.DataFrame] = "pred_perfiles_dag.csv",
    concepts_input: Optional[Union[str, pd.DataFrame]] = "concept.csv",
    output_csv: str = "informe_diagnostico_xestudiante.csv"
) -> pd.DataFrame:
    """
    Genera y exporta el informe diagnóstico docente en formato ancho (wide format).

    Consume las probabilidades a posteriori predichas para cada estudiante en los conceptos del temario
    y añade tres indicadores pedagógicos sintéticos para la toma de decisiones docentes:
        - Promedio_Dominio: Dominio global medio del alumno.
        - Total_Consolidados: Número de conceptos con probabilidad P > 0.75.
        - Total_Lagunas_Criticas: Número de conceptos con probabilidad P < 0.40.

    Args:
        pred_dag_input (str | pd.DataFrame, opcional): Ruta al CSV o DataFrame precargado
            con los perfiles predichos por el modelo DAG. Defaults to "pred_perfiles_dag.csv".
        concepts_input (str | pd.DataFrame, opcional): Ruta o DataFrame con la estructura de conceptos
            para extracción dinámica del catálogo. Defaults to "concept.csv".
        output_csv (str, opcional): Nombre del archivo CSV de salida.
            Defaults to "informe_diagnostico_xestudiante.csv".

    Returns:
        pd.DataFrame: Tabla procesada en formato wide con las columnas de conceptos y métricas resumen.
    """
    print("=== Generando Informe Diagnóstico Docente ===")

    # Cargamos la matriz de perfiles predichos por el modelo DAG (Estudiantes x Conceptos)
    if isinstance(pred_dag_input, pd.DataFrame):
        df_preds = pred_dag_input.copy()
    else:
        df_preds = pd.read_csv(find_file(pred_dag_input), index_col=0)

    # Identificación dinámica del catálogo de conceptos desde concepts_input o df_preds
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
        # Si no se dispone de c_df, se filtran dinámicamente las columnas de conceptos presentes (c01, c02, ...)
        available_concepts = [col for col in df_preds.columns if col.startswith('c')]

    # Creamos el DataFrame de trabajo manteniendo las probabilidades separadas por columnas
    df_report = df_preds[available_concepts].copy()

    # Redondeamos los valores a 4 decimales para mayor limpieza visual y precisión
    df_report[available_concepts] = df_report[available_concepts].round(4)

    # Añadimos métricas resumen pedagógicas para la toma de decisiones docentes
    # - Promedio de dominio general del alumno
    # - Total de conceptos consolidados (> 0.75)
    # - Total de lagunas críticas (< 0.40)
    df_report["Promedio_Dominio"] = df_report[available_concepts].mean(axis=1).round(4)
    df_report["Total_Consolidados"] = (df_report[available_concepts] > 0.75).sum(axis=1)
    df_report["Total_Lagunas_Criticas"] = (df_report[available_concepts] < 0.40).sum(axis=1)

    # Reordenamos para que las métricas resumen queden al final tras los 13 conceptos
    cols_ordered = available_concepts + ["Promedio_Dominio", "Total_Consolidados", "Total_Lagunas_Criticas"]
    df_report = df_report[cols_ordered]

    # Exportamos a formato CSV (con el ID de estudiante como índice)
    df_report.to_csv(output_csv)

    print(f"\nInforme diagnóstico wide exportado con éxito a '{output_csv}'")
    print(f"Dimensiones de la tabla: {df_report.shape} (Estudiantes x Columnas)")
    print("\nVista previa de los primeros registros:")
    print(df_report.head(5).to_string())
    print("\n" + "="*80 + "\n")

    return df_report

if __name__ == "__main__":
    generate_diagnostic_report()
