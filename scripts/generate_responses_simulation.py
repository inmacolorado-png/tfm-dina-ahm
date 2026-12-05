"""
    GENERADOR SINTÉTICO DE DATOS INDEPENDIENTE DEL MODELO EVALUADO (TFM IA ICL)
    ----------------------------------------------------------------------------
    Propósito:
        Generar datos de respuestas sintéticos evitando la auto-evaluación circular.
        Se complementa con un modelo psicométrico MIRT continuo con penalización por carga cognitiva y 
        complejidad operativa de cálculo (especialmente ítems con c02 y multi-competencia).

    Supuestos y parámetros del generador:
        1. Muestra y Perfiles: N = 300 estudiantes divididos en 4 perfiles reales:
           - Suspensos (~36%, N=108): mu_theta = -1.2
           - Aprobados Rasos (~19%, N=57): mu_theta = 0.0
           - Notables (~39%, N=117): mu_theta = 1.3
           - Excelentes (~6%, N=18): mu_theta = 2.8
        2. Dominio continuo (MIRT): Cada alumno 'i' tiene un vector continuo de aptitud
           theta_{i,c} ~ N(mu_theta, 0.5^2) para los 13 conceptos.
        3. Carga cognitiva y complejidad operativa (mejor que implementar cansancio posicional):
           Los ítems que evalúan el concepto c02 (Distribuciones muestrales) o que integran
           múltiples competencias (>= 3 conceptos) conllevan cálculo numérico y mayor
           sobrecarga operativa. Esto incrementa la probabilidad de error por cálculo 
           o presión de tiempo (delta_c3 = +0.05 a +0.08 en el slip/descuido), independientemente
           del orden en el que el alumno decida responderlos.
        4. Divergencia estructural (prerrequisitos ocultos):
           Se incorporan dependencias cruzadas secundarias no incluidas en el DAG oficial
           (ej. c08 recibe influencia de c03; c12 recibe influencia de c06).
        5. Mecanismo de respuesta compensatorio parcial (No-DINA):
           P(X_{ij}=1) = g_{ij} + (1 - s_{ij} - g_{ij}) * sigmoid(1.2 * (mean(theta_{i,k}) - d_j))
        6. Factor de variabilidad individual del estudiante (atención e impulsividad):
           - Factor de descuido/ansiedad individual: A_i ~ N(0, 0.2^2)
           - Factor de adivinación/azar individual: T_i ~ N(0, 0.2^2)
        7. Estructura de examen real (matriz dispersa):
           Cada estudiante responde únicamente a las ~25 preguntas de su examen asignado.
"""

# Inicialización e importación de librerías
import os
import pandas as pd
import numpy as np

# Importamos las funciones auxiliares
from utils import find_file, scipy_sigmoid, build_q_matrix

# Función de generación de datos sintéticos, con parámetros los ficheros de configuración y el número de estudiantes a simular
def generate_synthetic_data_byexam(
    concepts_input='concept.csv',
    items_input='item_dag.csv',
    q_matrix_input='q_matrix.csv', 
    n_students=300,
    seed=2026,
    output_dir='.'
)-> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Genera un conjunto de datos sintéticos independientes simulando respuestas de exámenes.

    Utiliza un modelo MIRT continuo con compensación parcial y penalización por carga cognitiva
      para generar las respuestas manifiestas (X), los perfiles latentes reales (alpha)
      y la matriz Q de relaciones ítem-concepto.

    Args:
        concepts_input (str | pd.DataFrame, optional): Ruta al CSV o DataFrame precargado
            con el catálogo de conceptos y prerrequisitos. Defaults to 'concept.csv'.
        items_input (str | pd.DataFrame, optional): Ruta al CSV o DataFrame precargado
            con los ítems y la matriz Q de examen. Defaults to 'item_dag.csv'.
        n_students (int, optional): Número total de estudiantes a simular. Defaults to 300.
        seed (int, optional): Semilla aleatoria para garantizar reproducibilidad. Defaults to 2026.
        output_dir (str, optional): Directorio donde exportar los CSVs. Si es None o vacío,
            únicamente se devuelven los DataFrames en memoria. Defaults to '.'.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Una tupla de DataFrames conteniendo:
            - responses (pd.DataFrame): Matriz dispersa de respuestas manifiestas (0, 1, NaN) [N x items].
            - alpha_ground_truth (pd.DataFrame): Perfiles de maestría binarios reales [N x K].
            - q_matrix (pd.DataFrame): Matriz Q binaria de ítems por concepto [items x K].
    """
    # Fijar semilla aleatoria para reproducibilidad
    np.random.seed(seed)
    print(f"=== INICIANDO GENERACIÓN DE DATOS SINTÉTICOS (N={n_students}) ===")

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
   # Carga o construcción de la Matriz Q
    if isinstance(q_matrix_input, pd.DataFrame):
        q_matrix = q_matrix_input
    elif isinstance(q_matrix_input, str):
        q_matrix = pd.read_csv(find_file(q_matrix_input), index_col=0)
    else:
        # Si no se recibe la Matriz Q, se genera dinámicamente con utils
        q_matrix = build_q_matrix(concepts_input=c_df, items_input=q_df)

    # EXTRACCIÓN DINÁMICA DE CONCEPTOS DESDE c_df
    # Buscamos si hay una columna típica ('concept_id', 'id', 'concept_cod') o usamos la primera columna por defecto
    possible_cols = ['concept_id', 'id', 'concept_cod', 'concept']
    col_name = next((col for col in possible_cols if col in c_df.columns), c_df.columns[0])
    concepts = c_df[col_name].astype(str).values.tolist()
    K = len(concepts)
    all_items = q_df['it_cod'].values.tolist()

    # Reconstrucción de la estructura de prerrequisitos: DAG + adición de redundancias ocultas
    parents_official = {}
    for _, row in c_df.iterrows():
        c = str(row['concept_cod']).strip()
        prereqs = row['prerequisites']
        parents_official[c] = [] if (pd.isna(prereqs) or str(prereqs).strip() == '') else [p.strip() for p in str(prereqs).split(',')]

    # Diccionario de dependencias ocultas/secundarias a generar, que no están presentes en el DAG original
    #   Definimos relaciones de prerrequisitos no modeladas oficialmente 
    #     para evaluar la robustez del motor ante contradicciones lógicas.
    hidden_dependencies = {
        'c08': ['c03'],  # Relación oculta c03 -> c08
        'c12': ['c06'],  # Relación oculta c06 -> c12
    }

    # Asignación de perfiles de rendimiento académico
    n_suspenso = int(0.36 * n_students)
    n_raso = int(0.19 * n_students)
    n_notable = int(0.39 * n_students)
    n_excelente = n_students - (n_suspenso + n_raso + n_notable)

    # Crea IDs de estudiantes 
    student_ids = [f'Estudiante_{i+1:03d}' for i in range(n_students)]
    profiles = (['Suspenso'] * n_suspenso + 
                ['Aprobado_Raso'] * n_raso + 
                ['Notable'] * n_notable + 
                ['Excelente'] * n_excelente)

    # Parámetro para el vector de aptitud por perfil de estudiante
    mu_map = {'Suspenso': -1.2, 'Aprobado_Raso': 0.0, 'Notable': 1.3, 'Excelente': 2.8}

    # Matriz vacía con estudiantes x K conceptos. Guardará las habilidades finales de todos los alumnos.
    theta_matrix = np.zeros((n_students, K))
    # A cada alumno se le asigna un perfil previo
    for i, prof in enumerate(profiles):
        # para cada perfil busca la media de habilidad esperada y genera distribución para cada concepto
        base_mu = mu_map[prof]
        theta_raw = np.random.normal(loc=base_mu, scale=0.5, size=K)
        # Revisa si el concepto actual c tiene padres o prerrequisitos
        for c_idx, c in enumerate(concepts):
            all_pars = parents_official[c] + hidden_dependencies.get(c, [])
            # si hay prerrequisitos, par_indices es la posición numérica de los padres
            #           parent_avg es la media de los padres en esos conceptos
            #           la nota theta_raw es una mezcla entre su habilidad propia y el promedio de lo que sabe en los temas previos
            if all_pars:
                par_indices = [concepts.index(p) for p in all_pars if p in concepts]
                parent_avg = np.mean(theta_raw[par_indices])
                theta_raw[c_idx] = 0.5 * theta_raw[c_idx] + 0.5 * parent_avg
        # matriz de habilidades ponderadas del alumno i       
        theta_matrix[i, :] = theta_raw

    # Matriz binaria alpha de dominio latente real (Ground Truth alpha)
    # Convierte las habilidades continuas de theta_matrix (datos tipo campana de Gauss) en una matriz binaria de 0s y 1s
    #           a partir del umbral media=0
    alpha_ground_truth = pd.DataFrame((theta_matrix > 0).astype(int), index=student_ids, columns=concepts)
    
    # Simula errores de impulsividad y descuido en estudiantes para introducir variabilidad
    impulsividad_estudiante = np.random.normal(loc=0.0, scale=0.2, size=n_students)
    descuido_estudiante = np.random.normal(loc=0.0, scale=0.2, size=n_students)

    # Parámetros psicométricos de ítems (dificultad, slip, guess y cálculo)
    item_difficulty = {}
    item_base_slip = {}
    item_base_guess = {}
    item_is_calculation = {}

    for idx_item, row in q_df.iterrows():
        item = str(row['it_cod']).strip()
        raw_concepts = [c.strip() for c in str(row['concept_cod']).split(',')]
        item_concepts = [c for c in raw_concepts if c in concepts]
                        
        item_difficulty[item] = np.random.normal(loc=-0.1, scale=0.5)
        # slip del 3% al 12%, guess del 12% al 30%
        item_base_slip[item] = np.clip(np.random.normal(loc=0.07, scale=0.02), 0.03, 0.12)
        item_base_guess[item] = np.clip(np.random.normal(loc=0.22, scale=0.03), 0.12, 0.30)
        
        # Identificar si es un ítem de cálculo o complejo: incluye c02 o tiene >= 3 conceptos
        is_calc = ('c02' in item_concepts) or (len(item_concepts) >= 3)
        item_is_calculation[item] = is_calc

    # AGRUPACIÓN POR EXAMEN REAL Y ASIGNACIÓN DE ESTUDIANTES
    # -------------------------------------------------------------------------
    # Agrupa ítems según convocatoria (año académico + momento de evaluación)
    exam_groups = q_df.groupby(['acad_yanom', 'eval_moment'])['it_cod'].apply(list).to_dict()
    exam_keys = list(exam_groups.keys())
    # Asigna un examen específico de forma rotatoria
    student_exams = [exam_keys[i % len(exam_keys)] for i in range(n_students)]
    # Inicialización de respuestas manifiestas a nulos
    responses = pd.DataFrame(np.nan, index=student_ids, columns=all_items)

    # Genera respuestas SOLO para los ítems del examen asignado al estudiante
    for i, (stud_id, ex_key) in enumerate(zip(student_ids, student_exams)):
        exam_items = exam_groups[ex_key]
        
        for item in exam_items:
            req_concepts = [c for c in concepts if q_matrix.loc[item, c] == 1]
            req_indices = [concepts.index(c) for c in req_concepts]
            
            stud_thetas = theta_matrix[i, req_indices]
            
            d_j = item_difficulty[item]
            # probabilidad de acierto: su habilidad media menos la dificultad del item
            z_ij = np.mean(stud_thetas) - d_j
            # Asegura que sea una probabilidad (valor entre 0 y 1)
            prob_mastery_effect = scipy_sigmoid(1.2 * z_ij)
            
            # Penalización por carga cognitiva de cálculo 
            carga_calculo = 0.06 if item_is_calculation[item] else 0.0
            
            s_ij = np.clip(item_base_slip[item] + 0.05 * descuido_estudiante[i] + carga_calculo, 0.02, 0.25)
            g_ij = np.clip(item_base_guess[item] + 0.05 * impulsividad_estudiante[i], 0.10, 0.35)
            
            # ecuación corregida del modelo que asegura acierto o azar
            p_correct = g_ij + (1.0 - s_ij - g_ij) * prob_mastery_effect
            p_correct = np.clip(p_correct, 0.01, 0.99)

            # Utiliza una distribución de Bernoulli para decidir si la probabilidad es 0 o 1.
            responses.loc[stud_id, item] = np.random.binomial(1, p_correct)

    # Calcula notas de los estudiantes según sus respuestas para comprobar ratios de perfiles
    # Sirve para comprobar si ha respetado los porcentajes 
    scores_per_student = responses.mean(axis=1, skipna=True)
    notas_0_10 = scores_per_student * 10.0

    df_notas = pd.DataFrame({
        'Estudiante': student_ids,
        'Perfil_Asignado': profiles,
        'Examen_Asignado': [f"{ex[0]}_{ex[1]}" for ex in student_exams],
        'Proporcion_Acierto': scores_per_student.values,
        'Nota_Final_0_10': notas_0_10.values
    })

    # EXPORTACIÓN y RETORNO de resultados
    # Asignar nombres a los índices antes de exportar
    responses.index.name = "Estudiante"
    alpha_ground_truth.index.name = "Estudiante"
    # Si el directorio del parámetro no existe no los genera, solo los devuelve, así nos ahoramos memoria si trabajamos en secuencial
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        responses.to_csv(os.path.join(output_dir, "responses_simuladas_X.csv"), encoding="utf-8")
        alpha_ground_truth.to_csv(os.path.join(output_dir, "alpha_perfiles.csv"), encoding="utf-8")
        df_notas.to_csv(os.path.join(output_dir, 'simulacion_notas_finales.csv'), index=False, encoding="utf-8")
        print(f" Ficheros guardados correctamente en: {output_dir}")
    else:
        print(f" No se guardaron ficheros, solo se devuelven: responses, alpha_ground_truth, q_matrix")
    print("\n--- RESUMEN DE LA SIMULACIÓN INDEPENDIENTE ---")
    print(f"Estudiantes simulados: {n_students}")
    print(f"Distribución global de notas alcanzada:")
    print(f" - Suspensos (<5.0):         {(notas_0_10 < 5.0).sum() / n_students * 100:.1f}%")
    print(f" - Aprobados Rasos (5.0-6.9): {((notas_0_10 >= 5.0) & (notas_0_10 < 7.0)).sum() / n_students * 100:.1f}%")
    print(f" - Notables (7.0-8.7):       {((notas_0_10 >= 7.0) & (notas_0_10 < 8.8)).sum() / n_students * 100:.1f}%")
    print(f" - Excelentes (>=8.8):        {(notas_0_10 >= 8.8).sum() / n_students * 100:.1f}%")
    
    # Devolver los dataframes para seguir trabajando en memoria
    return responses, alpha_ground_truth, q_matrix

if __name__ == '__main__':
    generate_synthetic_data_byexam()
