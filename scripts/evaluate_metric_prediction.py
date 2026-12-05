"""
    EVALUACIÓN Y VALIDACIÓN CRUZADA EN DOS NIVELES DEL MOTOR DINA-AHM (TFM IA ICL)
    -----------------------------------------------------------------------------
    Propósito:
        Ejecutar el protocolo de evaluación predictiva del motor probabilístico DINA-AHM
        frente a tres baselines de referencia (Dificultad empírica, TRI Rasch 1PL y DINA sin DAG)
        bajo diferentes longitudes de sonda (M = 3, 5, 10).
        También evaluar la recuperación del perfil latente de conceptos (alpha) frente al Ground Truth.

    Protocolo de evaluación en dos niveles (evitando Data Leakage):
        1. Nivel 1 (Outer Loop - Partición por estudiantes):
           División 70% Entrenamiento / 30% Test sobre N estudiantes. Los parámetros de
           dificultad (b_j), slip (s_j) y guess (g_j) se calibran exclusivamente en Train.
        2. Nivel 2 (Inner Loop - Máscaras sobre ítems ocultos):
           Para cada estudiante del conjunto de prueba, se observan M ítems (sonda) y se
           predice la probabilidad de acierto en los ítems restantes (ocultos).

    Evaluación dual (manifiesta y latente):
    - Nivel manifiesto (X): Calibración y discriminación en predicción de ítems (Brier, AUC, Acc, F1, Log-Loss).
    - Nivel latente (α): Recuperación directa del perfil real de competencias frente a Ground Truth
      (solo en datos sintéticos; la TRI y Dificultad registran N/A al no estimar espacio de conceptos).

    Exportación de métricas y perfiles:
        - CSV de métricas: Brier Score, AUC-ROC, Accuracy, F1-Score y Log-Loss.
        - CSVs de perfiles latentes: Predicciones continuas y binarizadas (DAG y No-DAG).

    Exportación de resultados:
        - CSV de métricas predictivas en ítems (X): 'resultados_validacion_completa.csv'
        - CSV de recuperación diagnóstica latente (α): 'resultados_recuperacion_alpha.csv'
        - CSVs de perfiles de competencias: 'pred_perfiles_dag.csv', 'pred_perfiles_nodag.csv' (y binarios).
"""

# Inicialización e importación de librerías
import os
import pandas as pd
import numpy as np
from typing import Tuple, Union, Optional
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, log_loss, brier_score_loss

# Importamos las funciones auxiliares
from utils import find_file
# Importamos la función del motor bayesiano 
from inference_engine_pgmpy import built_engine_pgmpy

# Función de cálculo de métricas de evaluación y predicción
def evaluate_metrics_and_predict(
    concepts_input: Union[str, pd.DataFrame] = 'concept.csv',
    items_input: Union[str, pd.DataFrame] = 'item_dag.csv',
    responses_input: Union[str, pd.DataFrame] = 'responses_simuladas_X.csv',
    alpha_input: Union[str, pd.DataFrame, None] = 'alpha_perfiles.csv',
    output_csv: str = 'resultados_validacion_completa.csv',
    output_alpha_csv: str = 'resultados_recuperacion_alpha.csv',
    train_ratio: float = 0.70,
    seed: int = 42,
    # Hiperparámetros del DAG
    pdom_base: float = 0.65,
    p_cpt_all_parents: float = 0.85,
    p_cpt_not_all_parents: float = 0.15,
    # Hiperparámetros de calibración de slip y guess
    factor_slip=0.20,         # Coeficiente multiplicador de (1 - p_j)
    factor_guess=0.30,        # Coeficiente multiplicador de p_j
    clip_slip=(0.05, 0.15),   # rangos de calibración para slip
    clip_guess=(0.15, 0.30),  # rangos de calibración para guess
    slip_fixed=None,          # Si se especifica, desactiva la calibración empírica 
    guess_fixed=None,
    # Parámetros de control para aligerar ejecución en los análisis de sensibilidad
    save_profiles: bool = True ,  # flag de control para trabajar solo en memoria 
    eval_baselines: bool = True   # flag de control para ejecutar la comparativa con los baselines o no
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Ejecuta el protocolo de validación cuantitativa en dos niveles y la inferencia de perfiles latentes.

    Args:
        concepts_input (str | pd.DataFrame, optional): Ruta al CSV o DataFrame precargado de conceptos.
            Defaults to 'concept.csv'.
        items_input (str | pd.DataFrame, optional): Ruta al CSV o DataFrame precargado de la matriz Q.
            Defaults to 'item_dag.csv'.
        responses_input (str | pd.DataFrame, optional): Ruta al CSV o DataFrame precargado con las
            respuestas manifiestas de los estudiantes. Defaults to 'responses_simuladas_X.csv'.
        alpha_input (str | pd.DataFrame, optional): Ruta al CSV o DataFrame precargado con los
            perfiles de los estudiantes (solo con datos sintéticos). Defaults to 'alpha_perfiles.csv'.
        output_csv (str, optional): Nombre del archivo CSV donde se exportarán las métricas globales.
            Defaults to 'resultados_validacion_completa.csv'.
        output_alpha_csv (str, optional): Nombre del archivo CSV donde se exportarán las comparativas de recuperación
            de perfiles de los estudiantes (solo con datos sintéticos). Defaults to 'resultados_recuperacion_alpha.csv'.
        train_ratio (float, optional): Proporción de estudiantes asignados a entrenamiento. Defaults to 0.70.
        seed (int, optional): Semilla aleatoria para reproducibilidad en la partición y muestreo. Defaults to 42.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            - res_df: DataFrame resumen con las métricas de evaluación (AUC, Brier, F1, Acc, Log-Loss).
            - df_pred_dag_cont: Perfiles latentes continuos predichos con DAG [N_test x K].
            - df_pred_dag_bin: Perfiles latentes binarizados predichos con DAG [N_test x K].
            - df_pred_nodag_cont: Perfiles latentes continuos predichos sin DAG (Baseline 3) [N_test x K].
            - df_pred_nodag_bin: Perfiles latentes binarizados predichos sin DAG (Baseline 3) [N_test x K].
            - res_alpha_df: DataFrame resumen con las métricas para la recuperación de perfiles alpha.
    
    Notes:
        - Si 'output_csv' incluye un directorio (ej. 'results/res.csv'), los CSVs de perfiles se guardan
          automáticamente en esa misma carpeta.
        - Las métricas de recuperación latente (α) se exportan a 'output_alpha_csv' únicamente cuando
          'alpha_input' está disponible (simulación sintética).

    Example:
        >>> res_df, dag_c, dag_b, nodag_c, nodag_b, alpha_rec_df = evaluate_metrics_and_predict()
        >>> print(res_df.head())
    """
    # semilla
    np.random.seed(seed)
    print(f"=== Cargando datos y estructurando el dominio para validación ===")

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
    
    # Gestionamos el archivo de respuestas a exámenes
    if isinstance(responses_input, pd.DataFrame):
        df_x = responses_input
    else:
        df_x = pd.read_csv(find_file(responses_input), index_col=0)

    # EXTRACCIÓN DINÁMICA DE CONCEPTOS DESDE c_df
    # Buscamos si hay una columna típica ('concept_id', 'id', 'concept_cod') o usamos la primera columna por defecto
    possible_cols = ['concept_id', 'id', 'concept_cod', 'concept']
    col_name = next((col for col in possible_cols if col in c_df.columns), c_df.columns[0])
    concepts = c_df[col_name].astype(str).values.tolist()
    # Instanciamos las dimensiones del espacio latente y manifiesto
    K = len(concepts)
    all_items = df_x.columns.tolist()
    N = len(df_x)

    # NIVEL 1 (Outer Loop): División 70% Train / 30% Test por estudiantes
    # =========================================================================
    print(
        f"=== Aplicando partición Train/Test ({int(train_ratio*100)}% /"
        f" {int((1-train_ratio)*100)}%) sobre {N} estudiantes ===")
    indices = np.arange(N)
    np.random.shuffle(indices)
    n_train = int(N * train_ratio)
    
    train_df = df_x.iloc[indices[:n_train]]
    test_df = df_x.iloc[indices[n_train:]]
    # Extraemos los valores en formato numpy para el motor
    X_train = train_df.values
    X_test = test_df.values

    # Estimación de parámetros en Train
    p_item_train = np.nanmean(X_train, axis=0)
    p_item_train = np.nan_to_num(p_item_train, nan=0.50)
    p_item_train = np.clip(p_item_train, 0.05, 0.95)

    # Estimación de vectores de slip y guess por ítem
    #    La calibración de los parámetros es empírica sobre la partición de entrenamiento
    #         a partir de la dificultad del ítem (proporción de aciertos)
    if slip_fixed is not None and guess_fixed is not None:
        # Escenario plano: Asigna valores fijos constantes sin depender de p_item_train
        slip_j = slip_fixed
        guess_j = guess_fixed
    else:
        # Escenario Calibrado: Aplica la fórmula heurística parametrizada
        slip_j = np.clip((1.0 - p_item_train) * factor_slip, clip_slip[0], clip_slip[1])
        guess_j = np.clip(p_item_train * factor_guess, clip_guess[0], clip_guess[1])
    # Parámetros para TRI (Rasch 1PL)
    b_irt = -np.log(p_item_train / (1.0 - p_item_train))

    # Invocación al motor pgmpy con los parámetros calibrados en el entrenamiento
    print("=== Instanciando motores pgmpy (con DAG y sin DAG) ===")
    model_dag, infer_dag = built_engine_pgmpy(concepts_input=c_df, items_input=q_df, slip=slip_j, guess=guess_j, incluir_dag=True,
                                              pdom_base=pdom_base, p_cpt_all_parents=p_cpt_all_parents,
                                                      p_cpt_not_all_parents=p_cpt_not_all_parents)
    if eval_baselines:
        model_nodag, infer_nodag = built_engine_pgmpy(concepts_input=c_df, items_input=q_df, slip=slip_j, guess=guess_j, incluir_dag=False,
                                                  pdom_base=pdom_base, p_cpt_all_parents=p_cpt_all_parents,
                                                          p_cpt_not_all_parents=p_cpt_not_all_parents)

    # NIVEL 2 (Inner Loop): Evaluación predictiva sobre exámenes ocultos (sondas M)
    # =================================================================================
    probe_lengths = [3, 5, 10]
    total_items_count = len(all_items)
    results = []

    print("=== Evaluando rendimiento predictivo por longitudes de sonda (ítems manifiestos X) ===")

    for M in probe_lengths:
        y_true_all, y_pred_dag, y_pred_nodag, y_pred_irt, y_pred_diff = ([], [], [], [], [])
        
        for i in range(len(X_test)):
            x_i = X_test[i, :]
            observed_idx = np.where(~np.isnan(x_i))[0]
            
            if len(observed_idx) <= M:
                continue
            # Muestreo aleatorio de ítems observados para la sonda (M) y ocultos (hidden)     
            np.random.seed(seed*1000 + i)
            probe_idx = np.random.choice(observed_idx, size=M, replace=False)
            hidden_idx = np.array([idx for idx in observed_idx if idx not in probe_idx])
            
            x_probe = x_i[probe_idx]
            x_hidden = x_i[hidden_idx]
            y_true_all.extend(x_hidden)

            # Se fijan las respuestas observadas en la sonda 
            evidence = {all_items[idx]: int(x_i[idx]) for idx in probe_idx}
            hidden_items = [all_items[idx] for idx in hidden_idx]

            # --- MODELO PROPUESTO (con DAG y pgmpy) ---
            res_dag = infer_dag.query(variables=hidden_items, evidence=evidence, joint=False)
            y_pred_dag.extend([res_dag[item].values[1] for item in hidden_items])

            if eval_baselines:
                # --- BASELINE 3 sin DAG / supuesto de independencia de variables concepto ---
                res_nodag = infer_nodag.query(variables=hidden_items, evidence=evidence, joint=False)
                y_pred_nodag.extend([res_nodag[item].values[1] for item in hidden_items])
            
                # --- BASELINE 2 Modelo TRI / IRT Rasch 1PL ---
                thetas = np.linspace(-4, 4, 80)
                liks = [np.sum(np.where(x_probe == 1, np.log(1/(1+np.exp(-(th - b_irt[probe_idx])))), np.log(1 - 1/(1+np.exp(-(th - b_irt[probe_idx])))))) for th in thetas]
                best_th = thetas[np.argmax(liks)]
                y_pred_irt.extend(1.0 / (1.0 + np.exp(-(best_th - b_irt[hidden_idx]))))

                # --- BASELINE 1 Dificultad marginal del ítem ---
                y_pred_diff.extend(p_item_train[hidden_idx])

        # Cálculo de métricas comparativas de rendimiento predictivo
        models = {'DINA-AHM (propuesto)': y_pred_dag}
        if eval_baselines:
            models['Baseline 3 (DINA sin DAG)'] = y_pred_nodag
            models['Baseline 2 (TRI Rasch 1PL)'] = y_pred_irt
            models['Baseline 1 (Dificultad Ítem)'] = y_pred_diff
       
        y_t = np.array(y_true_all)
        pct_total = (M / total_items_count) * 100
        pct_exam = (M / 25) * 100

        for name, y_p in models.items():
            y_p_c = np.clip(np.array(y_p), 1e-6, 1 - 1e-6)  # margen de error para no dividir por cero
            # binariza la probabilidad
            y_bin = (y_p_c >= 0.50).astype(int)
            
            results.append({
                'Sonda (M)': f"M={M} ({pct_exam:.0f}% del examen)",
                'Modelo': name,
                'Brier Score': brier_score_loss(y_t, y_p_c),
                'AUC-ROC': roc_auc_score(y_t, y_p_c),
                'Accuracy': accuracy_score(y_t, y_bin),
                'F1-Score': f1_score(y_t, y_bin),
                'Log-Loss': log_loss(y_t, y_p_c)
            })

    # Guardado y volcado de resultados formateados
    res_df = pd.DataFrame(results)
    res_df.to_csv(output_csv, index=False)

    print("==== RENDIMIENTO PREDICTIVO A NIVEL DE ÍTEM (X) COMPLETADO ====")
    print(res_df.to_string(index=False))
    
    # =========================================================================
    # INFERENCIA Y EXPORTACIÓN DE PERFILES DE CONCEPTOS LATENTES (c01, etc.)
    # =========================================================================
    print("=== Generando y exportando perfiles de conceptos latentes para análisis pedagógico ===")
    
    pred_dag_cont_list, pred_nodag_cont_list = [], []
    pred_dag_bin_list, pred_nodag_bin_list = [], []

    # Evaluamos los perfiles de los estudiantes del conjunto de prueba (X_test) o de todos
    for i in range(len(X_test)):
        x_i = X_test[i, :]
        observed_idx = np.where(~np.isnan(x_i))[0]
        evidence = {all_items[idx]: int(x_i[idx]) for idx in observed_idx}

        # A. Inferencia de conceptos con DAG
        p_dag_c, p_dag_b = [], []
        for c in concepts:
            res = infer_dag.query(variables=[c], evidence=evidence, show_progress=False)
            # Guardamos las probabilidades continuas y también binarizadas
            prob = float(res.values[1])
            p_dag_c.append(prob)
            p_dag_b.append(1 if prob >= 0.50 else 0)
        pred_dag_cont_list.append(p_dag_c)
        pred_dag_bin_list.append(p_dag_b)

        if eval_baselines:
            # B. Inferencia de conceptos sin DAG (Baseline 3)
            p_nodag_c, p_nodag_b = [], []
            for c in concepts:
                res = infer_nodag.query(variables=[c], evidence=evidence, show_progress=False)
                prob = float(res.values[1])
                p_nodag_c.append(prob)
                p_nodag_b.append(1 if prob >= 0.50 else 0)
            pred_nodag_cont_list.append(p_nodag_c)
            pred_nodag_bin_list.append(p_nodag_b)

    # Convertir a DataFrames asignando explícitamente el índice con los identificadores
    student_ids = test_df.index
    # DataFrames continuos (para trazas y analítica)
    df_pred_dag_cont = pd.DataFrame(pred_dag_cont_list, index=student_ids, columns=concepts)
    # DataFrames binarios (para mapas de calor e inconsistencias lógicas)
    df_pred_dag_bin = pd.DataFrame(pred_dag_bin_list, index=student_ids, columns=concepts)
    if eval_baselines:
        df_pred_nodag_cont = pd.DataFrame(pred_nodag_cont_list, index=student_ids, columns=concepts)
        df_pred_nodag_bin = pd.DataFrame(pred_nodag_bin_list, index=student_ids, columns=concepts)
    else:
        df_pred_nodag_cont = pd.DataFrame()
        df_pred_nodag_bin = pd.DataFrame()

    # Guardamos en CSV los perfiles
    #   Extraemos la carpeta de output_csv (si no hay carpeta, devuelve '')
    out_dir = os.path.dirname(output_csv)
    #   Exportamos manteniendo el índice y la etiqueta para los módulos siguientes
    if save_profiles:
        df_pred_dag_cont.to_csv(os.path.join(out_dir, "pred_perfiles_dag.csv"), index=True, index_label="Estudiante")
        df_pred_dag_bin.to_csv(os.path.join(out_dir, "pred_perfiles_dag_binario.csv"), index=True, index_label="Estudiante")
        if eval_baselines:
            df_pred_nodag_cont.to_csv(os.path.join(out_dir, "pred_perfiles_nodag.csv"), index=True, index_label="Estudiante")
            df_pred_nodag_bin.to_csv(os.path.join(out_dir, "pred_perfiles_nodag_binario.csv"), index=True, index_label="Estudiante")
        print(" Archivos de perfiles continuos y binarios guardados con éxito.")

    # EVALUACIÓN DE LA RECUPERACIÓN DEL PERFIL LATENTE (alpha). Solo en datos sintéticos.
    print("=== Evaluando precisión en la recuperación del perfil latente (alpha) ===")
    res_alpha_df = pd.DataFrame()
    df_gt_alpha = None
    if isinstance(alpha_input, pd.DataFrame):
        df_gt_alpha = alpha_input
    elif isinstance(alpha_input, str):
        try:
            df_gt_alpha = pd.read_csv(find_file(alpha_input), index_col=0)
        except Exception:
            df_gt_alpha = None

    if df_gt_alpha is not None:
        common_ids = student_ids.intersection(df_gt_alpha.index)
        if len(common_ids) > 0:
            y_true_alpha = df_gt_alpha.loc[common_ids, concepts].values.flatten()
            y_pred_dag_a = df_pred_dag_cont.loc[common_ids, concepts].values.flatten()
            if eval_baselines:
                y_pred_nodag_a = df_pred_nodag_cont.loc[common_ids, concepts].values.flatten()
            
            alpha_results = []
            
            # Modelo DAG
            y_p_dag_c = np.clip(y_pred_dag_a, 1e-6, 1 - 1e-6)
            y_bin_dag = (y_p_dag_c >= 0.50).astype(int)
            alpha_results.append({
                'Evaluación': 'Recuperación latente (alpha)',
                'Modelo': 'DINA-AHM (propuesto)',
                'Brier Score': brier_score_loss(y_true_alpha, y_p_dag_c),
                'AUC-ROC': roc_auc_score(y_true_alpha, y_p_dag_c),
                'Accuracy': accuracy_score(y_true_alpha, y_bin_dag),
                'F1-Score': f1_score(y_true_alpha, y_bin_dag),
                'Log-Loss': log_loss(y_true_alpha, y_p_dag_c),
                'Observaciones': 'Inferencia probabilística con prior DAG activo'
            })
            if eval_baselines:
                # Baseline 3 (sin DAG)
                y_p_nodag_c = np.clip(y_pred_nodag_a, 1e-6, 1 - 1e-6)
                y_bin_nodag = (y_p_nodag_c >= 0.50).astype(int)
                alpha_results.append({
                    'Evaluación': 'Recuperación latente (alpha)',
                    'Modelo': 'Baseline 3 (DINA sin DAG)',
                    'Brier Score': brier_score_loss(y_true_alpha, y_p_nodag_c),
                    'AUC-ROC': roc_auc_score(y_true_alpha, y_p_nodag_c),
                    'Accuracy': accuracy_score(y_true_alpha, y_bin_nodag),
                    'F1-Score': f1_score(y_true_alpha, y_bin_nodag),
                    'Log-Loss': log_loss(y_true_alpha, y_p_nodag_c),
                    'Observaciones': 'Inferencia probabilística con supuestos de independencia'
                })
                # Baselines 1 y 2
                for b_name in ['Baseline 2 (TRI Rasch 1PL)', 'Baseline 1 (Dificultad Ítem)']:
                    alpha_results.append({
                        'Evaluación': 'Recuperación latente (alpha)',
                        'Modelo': b_name,
                        'Brier Score': 'N/A',
                        'AUC-ROC': 'N/A',
                        'Accuracy': 'N/A',
                        'F1-Score': 'N/A',
                        'Log-Loss': 'N/A',
                        'Observaciones': 'No aplicable (Modelo unidimensional a nivel de ítem, no estima conceptos)'
                    })
            
            res_alpha_df = pd.DataFrame(alpha_results)
            res_alpha_df.to_csv(os.path.join(out_dir, output_alpha_csv), index=False)
            print("\n================================================================================")
            print("  ANÁLISIS DE RECUPERACIÓN DEL PERFIL LATENTE DE CONCEPTOS (GROUND TRUTH ALPHA) ")
            print("================================================================================")
            print(res_alpha_df.to_string(index=False))
            print("================================================================================\n")
    else:
        print(" Nota: Muestra real o sin Ground Truth (alpha_perfiles.csv). Se omite la evaluación directa de alpha.")

    # Devolver los dataframes para seguir trabajando en memoria
    return res_df, df_pred_dag_cont, df_pred_dag_bin, df_pred_nodag_cont,  df_pred_nodag_bin,  res_alpha_df

if __name__ == '__main__':
    evaluate_metrics_and_predict()
