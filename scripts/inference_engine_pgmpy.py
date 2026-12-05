"""
    CONSTRUCCIÓN DE UNA RED BAYESIANA DINA-AHM mediante pgmpy (TFM IA ICL)
    -----------------------------------------------------------------------
    Propósito:
        Utilizar el motor probabilístico de pgmpy para el diagnóstico cognitivo de estudiantes.

    Supuestos y parámetros del motor:
        - concepts_input: ruta a concept.csv o dataFrame de conceptos y prerrequisitos.
        - items_input: ruta a item_dag.csv o dataFrame de la matriz Q (ítems y conceptos).
        - slip: float, list, np.ndarray o dict con el parámetro de descuido (s_j).
        - guess: float, list, np.ndarray o dict con el parámetro de adivinanción (g_j).
        - incluir_dag: por defecto se incluye, si False ejecuta un modelo donde cada concepto es una variable independiente. 
                       Permite alternar entre modelo con DAG y modelo de independientes (Baseline sin DAG).
        - pdom_base: float (por defecto 0.65). Probabilidad de dominio base, priori P(c_k=1) en nodos raíz.
        - p_cpt_all_parents: float (por defecto 0.85). Probabilidad condicional si se cumplen todos los prerrequisitos.
        - p_cpt_not_all_parents: float (default 0.15). Probabilidad condicional si falla algún prerrequisito.
"""
# Inicialización e importación de librerías
import pandas as pd
import numpy as np
import os
from typing import Tuple, Union, Dict, List, Optional
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Importamos las funciones auxiliares
from utils import find_file

# motor bayesiano
def built_engine_pgmpy(
    concepts_input: Union[str, pd.DataFrame] = 'concept.csv',
    items_input: Union[str, pd.DataFrame] = 'item_dag.csv',
    slip: Union[float, list, np.ndarray, dict] = 0.10,
    guess: Union[float, list, np.ndarray, dict] = 0.25,
    incluir_dag: bool = True,
    pdom_base: float = 0.65,                 
    p_cpt_all_parents: float = 0.85,
    p_cpt_not_all_parents: float = 0.15
) -> Tuple[DiscreteBayesianNetwork, VariableElimination]:
    """
    Construye y valida la Red Bayesiana DINA-AHM utilizando el motor pgmpy.

    Genera la estructura dirigida acíclica (DAG) de prerrequisitos entre conceptos y 
    las relaciones de evaluación ítem-concepto. Calcula las Tablas de Probabilidad 
    Condicional (CPTs) para los nodos latentes y para los ítems manifiestos 
    mediante la compuerta conjuntiva DINA (Noisy-AND).
    Parametriza las probabilidades de las CPT del DAG para permitir el análisis de sensibilidad hiperparamétrica.

    Args:
        concepts_input (str | pd.DataFrame, optional): Ruta al CSV o DataFrame precargado
            con el catálogo de conceptos y sus prerrequisitos. Defaults to 'concept.csv'.
        items_input (str | pd.DataFrame, optional): Ruta al CSV o DataFrame precargado
            con la matriz Q y mapa de ítems. Defaults to 'item_dag.csv'.
        slip (float | list | np.ndarray | dict, optional): Parámetro(s) de descuido (s_j)
            por ítem o global. Defaults to 0.10.
        guess (float | list | np.ndarray | dict, optional): Parámetro(s) de adivinación (g_j)
            por ítem o global. Defaults to 0.25.
        incluir_dag (bool, optional): Si es True, incluye los arcos de prerrequisitos del DAG.
            Si es False, asume independencia entre conceptos (Baseline 3). Defaults to True.
        pdom_base: (float): Probabilidad de dominio base, priori P(c_k=1) en nodos raíz. Defaults to 0.65. 
        p_cpt_all_parents (float): Probabilidad condicional si se cumplen todos los prerrequisitos. Defaults to 0.85.
        p_cpt_not_all_parents(float): Probabilidad condicional si falla algún prerrequisito. Defaults to 0.15.

    Returns:
        Tuple[DiscreteBayesianNetwork, VariableElimination]: Una tupla con:
            - model (DiscreteBayesianNetwork): Objeto de la Red Bayesiana pgmpy construido y validado.
            - infer (VariableElimination): Motor de inferencia exacta mediante Eliminación de Variables.

    Raises:
        AssertionError: Si la CPT no es estocásticamente consistente o si existen ciclos en el grafo.
        FileNotFoundError: Si los archivos de configuración no son localizados.

    Example:
        >>> from inference_engine_pgmpy import built_engine_pgmpy
        >>> model, infer = built_engine_pgmpy(incluir_dag=True)
        >>> print(type(infer))
        <class 'pgmpy.inference.ExactInference.VariableElimination'>
    """
    print(f"=== INICIANDO la estructura de la red bayesiana ===")

    # ARCHIVOS DE CONFIGURACIÓN DEL DOMINIO
    #  Acepta un nombre de fichero para abrir o un dataframe pre-cargado del pipeline
    #    Si es texto, busca y lee; si ya es DataFrame, lo usa directo
    if isinstance(concepts_input, pd.DataFrame):
        c_df = concepts_input
    else:
        c_df = pd.read_csv(find_file(concepts_input), sep=None, engine='python', encoding='latin1')
    if isinstance(items_input, pd.DataFrame):
        q_df = items_input
    else:
        q_df = pd.read_csv(find_file(items_input), sep=None, engine='python', encoding='utf8')

    # EXTRACCIÓN DINÁMICA DE CONCEPTOS DESDE c_df
    # Buscamos si hay una columna típica ('concept_id', 'id', 'concept_cod') o usamos la primera columna por defecto
    possible_cols = ['concept_id', 'id', 'concept_cod', 'concept']
    col_name = next((col for col in possible_cols if col in c_df.columns), c_df.columns[0])
    concepts = c_df[col_name].astype(str).values.tolist()

 # Construcción de aristas del DAG - Topología   
 # ============================================
    edges = []
    # Aristas del DAG: Dependencias conceptuales (concepto prerrequisito -> concepto hijo)
    # (solo si incluir_dag=True)
    if incluir_dag:
        for _, row in c_df.iterrows():
            child = str(row['concept_cod']).strip()
            prereqs = row['prerequisites']
            if pd.notna(prereqs) and str(prereqs).strip() != '':
                for parent in str(prereqs).split(','):
                    edges.append((parent.strip(), child))
               
    # Aristas de evaluación: relaciones (concepto latente -> ítem manifiesto de la matriz Q)
    for _, row in q_df.iterrows():
        item = str(row['it_cod']).strip()
        item_concepts = [c.strip() for c in str(row['concept_cod']).split(',') if c.strip() in concepts]
        for c in item_concepts:
            edges.append((c, item))

    print(f" Topología generada. Abriendo BayesianNetwork con {len(edges)} aristas.")

    # Instanciamos el modelo con las aristas configuradas
    # Si existiera una relación circular daría el error "Cycles  ar not allowed".
    model = DiscreteBayesianNetwork(edges)
 
 # Construcción de las TABLAS DE PROBABILIDAD CONDICIONAL (CPTs) - CONCEPTOS LATENTES   
 # =====================================================================================
    cpds = []

  # Modelamos la probabilidad de que un estudiante domine un concepto en función de sus padres.
    for _, row in c_df.iterrows():
        c = str(row['concept_cod']).strip()
        prereqs = row['prerequisites']

        # Caso A: Si no hay DAG o el nodo no tiene prerrequisitos -> Prior independiente
        if not incluir_dag or pd.isna(prereqs) or str(prereqs).strip() == '':
            # Asignamos una probabilidad a priori parametrizada, por defecto moderada (35% no domina, 65% domina)
            cpd = TabularCPD(variable=c, variable_card=2, values=[[1.0-pdom_base], [pdom_base]])
        else:
            # Caso B: Nodo con prerrequisitos (requiere cumplir dependencias lógicas)
            p_list = [p.strip() for p in str(prereqs).split(',')]
            n_parents = len(p_list)
            
            values_mastery, values_no_mastery = [], []
            # Generación de la tabla de verdad combinatoria para todos los estados de los padres (2^n)
            for i in range(2**n_parents):
                # Se evalúa si se cumplen TODOS los prerrequisitos (último estado de la combinación binaria)
                all_parents_ok = (i == (2**n_parents - 1))
                p_dom = p_cpt_all_parents if all_parents_ok else p_cpt_not_all_parents
                values_mastery.append(p_dom)
                values_no_mastery.append(1.0 - p_dom)

         # Definición formal de la CPT condicional (cardinalidad 2 para cada padre: [2, 2, ...])
            cpd = TabularCPD(
                variable=c, variable_card=2,
                values=[values_no_mastery, values_mastery],
                evidence=p_list, evidence_card=[2] * n_parents
            )
        cpds.append(cpd)

 # Construcción de las TABLAS DE PROBABILIDAD CONDICIONAL (CPTs) - ÍTEMS MANIFIESTOS (Modelo DINA / Noisy-AND)  
 # ============================================================================================================
    # Vinculamos las respuestas observables a los ítems utilizando los parámetros:
    # - slip: Probabilidad de fallar el ítem aun dominando todos los conceptos requeridos.
    # - guess : Probabilidad de acertar el ítem por adivinanza sin dominar los conceptos.
    # Definimos valores fallback para ellos por si acaso
    default_slip_fallback = (float(np.mean(list(slip.values())))
        if isinstance(slip, dict) and len(slip) > 0
        else (slip if isinstance(slip, (float, int)) else 0.10))
    default_guess_fallback = (float(np.mean(list(guess.values())))
        if isinstance(guess, dict) and len(guess) > 0
        else (guess if isinstance(guess, (float, int)) else 0.25))
    #
    for i_idx, row in q_df.iterrows():
        item = str(row['it_cod']).strip()
        item_concepts = [c.strip() for c in str(row['concept_cod']).split(',') if c.strip() in concepts]
        n_req = len(item_concepts)

        # Selección adaptativa del slip y guess específicos del ítem   
        if isinstance(slip, dict):
            s_val = slip.get(item, default_slip_fallback)
        elif isinstance(slip, (list, np.ndarray)):
            s_val = slip[i_idx]
        else:
            s_val = slip

        if isinstance(guess, dict):
            g_val = guess.get(item, default_guess_fallback)
        elif isinstance(guess, (list, np.ndarray)):
            g_val = guess[i_idx]
        else:
            g_val = guess

        values_correct, values_incorrect = [], []
        for i in range(2**n_req):
            all_req_ok = (i == (2**n_req - 1))
            p_corr = (1.0 - s_val) if all_req_ok else g_val
            values_correct.append(p_corr)
            values_incorrect.append(1.0 - p_corr)
           
        cpd_item = TabularCPD(
            variable=item, variable_card=2,
            values=[values_incorrect, values_correct],
            evidence=item_concepts, evidence_card=[2] * n_req
        )
        cpds.append(cpd_item)

    # Añadir las CPDs al modelo
    model.add_cpds(*cpds)
    # Validar que el modelo es consistente matemáticamente: 
    # - Comprueba que las distribuciones de probabilidad suman 1.0 en cada columna
    # - que la estructura sigue siendo un DAG acíclico
    # - que los padres de cada CPT coinciden con los arcos del grafo
    assert model.check_model(), ("Error en la estructura CPT del modelo pgmpy.")
    print("Modelo pgmpy construido y validado exitosamente.")
   
    # Configuración del motor de inferencia
    infer = VariableElimination(model)
    return model, infer

if __name__ == '__main__':
    # Requiere tener instalada la pgmpy
    model, infer = built_engine_pgmpy()
  # Ejemplo de uso en local pasando los dataframes ya cargados 
  # model, infer = built_engine_pgmpy(concepts_input=c_df, items_input=q_df)


  