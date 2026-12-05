"""
    ANÁLISIS DE COHERENCIA PEDAGÓGICA E INCONSISTENCIAS LÓGICAS DE PRERREQUISITOS (TFM IA ICL)
    ---------------------------------------------------------------------------------------
    Propósito:
        Evaluar la coherencia pedagógica del diagnóstico latente de conceptos (c01 a c13).
        Calcula el porcentaje de estudiantes con perfiles incoherentes y el número total
        de inconsistencias lógicas de prerrequisito (casos donde c_hijo = 1 pero algún c_padre = 0).

    Modelos Evaluados:
        - Ground Truth: Perfiles latentes reales de los estudiantes simulados.
        - Modelo DAG (propuesto): Red Bayesiana DINA-AHM con jerarquía DAG activa (incluir_dag=True).
        - Baseline 3 (Sin DAG / Indep): Modelo DINA con conceptos independientes (incluir_dag=False).
        - Baselines 1 y 2 (TRI e Ítem): Modelos unidimensionales a nivel de ítem (N/A para perfiles).
"""
# Inicialización e importación de librerías
import os
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union

# Importamos las funciones auxiliares
from utils import find_file

# Función auxiliar de verificación de inconsistencias de prerrequisito
#   Calcula el número de estudiantes con perfiles incoherentes y el total de inconsistencias de prerrequisitos.
def calcular_inconsistencias(df_preds: pd.DataFrame,parents: Dict[str, List[str]],
    concepts: Optional[List[str]] = None) -> Tuple[int, int]:
    """
    Calcula el número de estudiantes incoherentes y el total de violaciones de prerrequisitos.

    Itera sobre la matriz de perfiles binarios de los estudiantes y verifica para cada
    concepto dominado (c_hijo = 1) si todos sus prerrequisitos en el DAG (c_padres) están
    igualmente dominados (valor 1). Si algún padre es 0, se contabiliza una inconsistencia.

    Args:
        df_preds (pd.DataFrame): DataFrame con la matriz de perfiles binarios [N x K].
        parents (Dict[str, List[str]]): Diccionario con la lista de conceptos padres por cada concepto.
        concepts (List[str], optional): Lista de códigos de conceptos a evaluar. Si es None,
            se extraen de las llaves del diccionario `parents`. Defaults to None.

    Returns:
        Tuple[int, int]: Una tupla conteniendo:
            - incoherent_students (int): Número de estudiantes con al menos una incoherencia.
            - total_inconsistency (int): Número total acumulado de violaciones de prerrequisitos.
    """
    if concepts is None:
        concepts = list(parents.keys())
        
    total_inconsistency = 0
    incoherent_students = 0

    for i in range(len(df_preds)):
        student_inc = 0
        for c in concepts:
            p_list = parents[c]
            if p_list and df_preds.iloc[i][c] == 1:
                # Comprueba si todos los padres están dominados (valor 1)
                parents_mastered = df_preds.iloc[i][p_list].prod() == 1
                if not parents_mastered:
                    student_inc += 1
        if student_inc > 0:
            incoherent_students += 1
        total_inconsistency += student_inc

    return incoherent_students, total_inconsistency

# Función de evaluación de inconsistencias
def evaluate_logic_inconsistencies(
    concepts_input: Union[str, pd.DataFrame] = "concept.csv",
    file_gt: Union[str, pd.DataFrame, None] = "alpha_perfiles.csv",
    pred_dag_input: Union[str, pd.DataFrame] = "pred_perfiles_dag_binario.csv",
    pred_nodag_input: Union[str, pd.DataFrame] = "pred_perfiles_nodag_binario.csv",
    output_csv: str = "resultados_inconsistencias_prerrequisitos.csv"
) -> pd.DataFrame:
    """
    Audita la validez estructural y coherencia lógica de las predicciones de conceptos
    sobre una muestra de test.

    Compara los perfiles latentes del Ground Truth, el Modelo DAG propuesto y el Baseline 3 (sin DAG),
    generando una tabla de resumen con el porcentaje de estudiantes con incoherencias y el volumen
    total de inconsistencias lógicas detectadas.

    Args:
        concepts_input (str | pd.DataFrame, optional): Ruta o DataFrame con el mapa de conceptos y prerrequisitos.
            Defaults to "concept.csv".
        file_gt (str | pd.DataFrame, optional): Ruta o DataFrame con los perfiles latentes reales.
            Defaults to "alpha_perfiles.csv".
        pred_dag_input (str | pd.DataFrame, optional): Ruta o DataFrame con los perfiles binarios del modelo DAG.
            Defaults to "pred_perfiles_dag_binario.csv".
        pred_nodag_input (str | pd.DataFrame, optional): Ruta o DataFrame con perfiles binarios del modelo sin DAG.
            Defaults to "pred_perfiles_nodag_binario.csv".
        output_csv (str, optional): Nombre del archivo CSV de salida con el resumen de incoherencias.
            Defaults to "resultados_inconsistencias_prerrequisitos.csv".

    Returns:
        pd.DataFrame: DataFrame consolidado con los indicadores de coherencia pedagógica por modelo.

    Example:
        >>> from evaluate_inconsistencies import evaluate_logic_inconsistencies
        >>> res_df = evaluate_logic_inconsistencies()
    """
    print("=== Cargando estructuras del dominio y respuestas observadas ===")

    #  Acepta un nombre de fichero para abrir o un dataframe pre-cargado del pipeline en los 4 ficheros de input
    #    Si es texto, busca y lee; si ya es DataFrame, lo usa directo
    if isinstance(concepts_input, pd.DataFrame):
        c_df = concepts_input
    else:
        c_df = pd.read_csv(find_file(concepts_input), sep=None, engine='python', encoding='latin1')

    if isinstance(pred_dag_input, pd.DataFrame):
        df_pred_dag = pred_dag_input
    else:
        df_pred_dag = pd.read_csv(find_file(pred_dag_input), index_col=0)

    if isinstance(pred_nodag_input, pd.DataFrame):
        df_pred_nodag = pred_nodag_input
    else:
        df_pred_nodag = pd.read_csv(find_file(pred_nodag_input), index_col=0)

    # alpha_perfiles no existen si pasamos el fichero de dattos reales
    df_gt = None
    if isinstance(file_gt, pd.DataFrame):
        df_gt = file_gt
    elif isinstance(file_gt, str):
        try:
            df_gt = pd.read_csv(find_file(file_gt), index_col=0)
        except Exception:
            df_gt = None

    # EXTRACCIÓN DINÁMICA DE CONCEPTOS DESDE c_df
    # Buscamos si hay una columna típica ('concept_id', 'id', 'concept_cod') o usamos la primera columna por defecto
    possible_cols = ['concept_id', 'id', 'concept_cod', 'concept']
    col_name = next((col for col in possible_cols if col in c_df.columns), c_df.columns[0])
    concepts = c_df[col_name].astype(str).values.tolist()

    # K = len(concepts)
    # N = len(df_gt)              # Tamaño total para Ground Truth
    N_test = len(df_pred_dag)   # Tamaño del conjunto de test para los modelos

    # Reconstrucción de prerrequisitos del DAG
    parents = {}
    for _, row in c_df.iterrows():
        c = str(row['concept_cod']).strip()
        prereqs = row['prerequisites']
        parents[c] = [] if (pd.isna(prereqs) or str(prereqs).strip() == '') else [p.strip() for p in str(prereqs).split(',')]

    print("=== Evaluando inconsistencias de prerrequisitos lógicos ===")

    # Calculamos inconsistencias a partir del diccionario 'parents' y la lista 'concepts'
    dag_inc, dag_tot = calcular_inconsistencias(df_pred_dag, parents, concepts)

    if df_gt is not None:
        # Filtramos Ground Truth para usar la misma muestra de test N_test
        common_ids = df_pred_dag.index.intersection(df_gt.index)
        df_gt_test = df_gt.loc[common_ids] if len(common_ids) > 0 else df_gt.iloc[:N_test]
        N_gt_eval = len(df_gt_test)

        gt_inc, gt_tot = calcular_inconsistencias(df_gt_test, parents, concepts)
        gt_row = {
            "Modelo": "Ground Truth (Perfiles reales)",
            "Nivel de Inferencia": "Latente Multidimensional (Alpha)",
            "Muestra (N)": N_gt_eval,
            "Estudiantes inconsistentes (n)": gt_inc,
            "Inconsistentes (%)": f"{gt_inc / N_gt_eval * 100:.2f}%",
            "Total inconsistencias": gt_tot,
            "Inconsistencias por estudiante": f"{gt_tot / N_gt_eval:.2f}",
            "Observaciones": "Perfiles de dominio reales de test con ruido",
        }
    else:
        gt_row = {
            "Modelo": "Ground Truth (Perfiles reales)",
            "Nivel de Inferencia": "Latente Multidimensional (Alpha)",
            "Muestra (N)": "N/A",
            "Estudiantes inconsistentes (n)": "N/A",
            "Inconsistentes (%)": "N/A",
            "Total inconsistencias": "N/A",
            "Inconsistencias por estudiante": "N/A",
            "Observaciones": "No disponible en muestra real",
        }

    # Resúmenes de resultados 
    summary_data = [
        gt_row,
        {
            "Modelo": "DINA-AHM (propuesto)",
            "Nivel de Inferencia": "Latente Multidimensional (DINA-AHM)",
            "Muestra (N)": N_test,
            "Estudiantes inconsistentes (n)": dag_inc,
            "Inconsistentes (%)": f"{dag_inc / N_test * 100:.2f}%",
            "Total inconsistencias": dag_tot,
            "Inconsistencias por estudiante": f"{dag_tot / N_test:.2f}",
            "Observaciones": "Estructura jerárquica de prerrequisitos activa",
        }
    ]
    # si no he han evaluado baselines df_pred_nodag estará vacío
    if not df_pred_nodag.empty:
        nodag_inc, nodag_tot = calcular_inconsistencias(df_pred_nodag, parents, concepts)
        summary_data.extend([
        {
            "Modelo": "Baseline 3 (DINA sin DAG)",
            "Nivel de Inferencia": "Latente Multidimensional (Prior Plano)",
            "Muestra (N)": N_test,
            "Estudiantes inconsistentes (n)": nodag_inc,
            "Inconsistentes (%)": f"{nodag_inc / N_test * 100:.2f}%",
            "Total inconsistencias": nodag_tot,
            "Inconsistencias por estudiante": f"{nodag_tot / N_test:.2f}",
            "Observaciones": "Asume independencia completa entre conceptos",
        },
        {
            "Modelo": "Baseline 2 (TRI Rasch 1PL)",
            "Nivel de Inferencia": "Unidimensional Ítem (habilidad)",
            "Muestra (N)": N_test,
            "Estudiantes inconsistentes (n)": "N/A",
            "Inconsistentes (%)": "N/A",
            "Total inconsistencias": "N/A",
            "Inconsistencias por estudiante": "N/A",
            "Observaciones": "Modelo de respuesta a ítem (no estima perfiles de concepto)",
        }, 
        {
            "Modelo": "Baseline 1 (Dificultad Ítem)",
            "Nivel de Inferencia": "Unidimensional Ítem (dificultad b_j)",
            "Muestra (N)": N_test,
            "Estudiantes inconsistentes (n)": "N/A",
            "Inconsistentes (%)": "N/A",
            "Total inconsistencias": "N/A",
            "Inconsistencias por estudiante": "N/A",
            "Observaciones": "Modelo de respuesta a ítem (no estima perfiles de concepto)",
        }])

    res_df = pd.DataFrame(summary_data)
    res_df.to_csv(output_csv, index=False, encoding="utf-8")

    print("\n====================================================================================================")
    print("  ANÁLISIS DE COHERENCIA PEDAGÓGICA E INCONSISTENCIAS LÓGICAS DE PRERREQUISITOS EN CONCEPTOS ")
    print("====================================================================================================")
    print(res_df.to_string(index=False))
    print("====================================================================================================\n")
    
    return res_df

if __name__ == '__main__':
    evaluate_logic_inconsistencies()
