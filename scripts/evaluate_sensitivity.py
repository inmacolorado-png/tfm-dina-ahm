"""
    ANÁLISIS DE SENSIBILIDAD MULTI-SEMILLA (TFM IA ICL)
    -----------------------------------------------------------------
    Propósito:
        Ejecutar el análisis de sensibilidad hiperparamétrica a través de N semillas
        distintas en la generación sintética, promediando las métricas
        y verificando la estabilidad de los escenarios sin depender del ruido de una sola muestra.

    Escenarios evaluados:
        - Escenario 0: Base (propuesto)      -> Prior=0.65, CPT=0.85/0.15, s_j/g_j calibrados por p_j
        - Escenario 1: Restrictivo           -> Prior=0.65, CPT=0.90/0.10, s_j/g_j calibrados por p_j
        - Escenario 2: Permisivo             -> Prior=0.65, CPT=0.75/0.25, s_j/g_j calibrados por p_j
        - Escenario 3: Base plano            -> Prior=0.65, CPT=0.85/0.15, slip=0.10, guess=0.25 fijos
        - Escenario 4: Restrictivo plano     -> Prior=0.65, CPT=0.90/0.10, slip=0.10, guess=0.25 fijos
        - Escenario 5: Muy restrictivo       -> Prior=0.65, CPT=0.95/0.05, s_j/g_j calibrados por p_j

    Protocolo de generación del análisis:
        1. Generación de N muestras sintéticas independientes con semillas aleatorias variadas.
        2. Inferencia en tiempo de ejecución omitiendo baselines (eval_baselines=False) y archivos en disco (save_profiles=False).
        3. Cálculo y exportación de medias y desviaciones típicas (μ ± σ).

    Exportación de resultados:
        - CSV consolidado con resumen estocástico: 'resultados_analisis_sensibilidad.csv'
"""

import os
import pandas as pd
import numpy as np

# Importamos las funciones auxiliares y módulos del pipeline del TFM
from generate_responses_simulation import generate_synthetic_data_byexam
from evaluate_metric_prediction import evaluate_metrics_and_predict
from evaluate_inconsistencies import evaluate_logic_inconsistencies

def run_sensitivity(
    seeds: list[int] = [2026, 2027, 2028, 2029, 2030],
    output_summary_csv: str = "resultados_analisis_sensibilidad.csv"
) -> pd.DataFrame:
    """
    Ejecuta el protocolo de análisis de sensibilidad hiperparamétrica.

    Args:
        seeds (List[int], optional): Lista de semillas aleatorias para generar múltiples muestras.
            Defaults to [2026, 2027, 2028, 2029, 2030].
        output_summary_csv (str, optional): Ruta del CSV donde se guardará la tabla consolidada.
            Defaults to "resultados_analisis_sensibilidad.csv".

    Returns:
        pd.DataFrame: DataFrame con la media y desviación típica (μ ± σ) de todas las métricas por escenario.

    Example:
        >>> df_mc = run_sensitivity(seeds=[101, 102, 103])
        >>> print(df_mc.head())
    """
    # DEFINICIÓN FORMAL DE LOS ESCENARIOS EXPERIMENTALES
    #   Configuración hiperparamétrica de las CPTs, priors basales y calibración de ruido (s_j, g_j)
    escenarios = {
        "0. Base (Propuesto)": {
            "pdom_base": 0.65, "p_cpt_all": 0.85, "p_cpt_not": 0.15, 
            "slip_fixed": None, "guess_fixed": None,
            "desc": "Prior 0.65 | CPT 0.85/0.15 | Calibración empírica p_j"
        },
        "1. Restrictivo (Bajo Ruido)": {
            "pdom_base": 0.65, "p_cpt_all": 0.90, "p_cpt_not": 0.10, 
            "slip_fixed": None, "guess_fixed": None,
            "desc": "Prior 0.65 | CPT 0.90/0.10 | Alto acoplamiento DAG (p_j)"
        },
        "2. Permisivo (Alto Ruido)": {
            "pdom_base": 0.65, "p_cpt_all": 0.75, "p_cpt_not": 0.25, 
            "slip_fixed": None, "guess_fixed": None,
            "desc": "Prior 0.65 | CPT 0.75/0.25 | Mayor holgura rutas alt (p_j)"
        },
        "3. Base Plano (Sin p_j)": {
            "pdom_base": 0.65, "p_cpt_all": 0.85, "p_cpt_not": 0.15,
            "slip_fixed": 0.10, "guess_fixed": 0.25,
            "desc": "Prior 0.65 | CPT 0.85/0.15 | Ruido fijo (s=0.10, g=0.25)"
        },
        "4. Restrictivo Plano (Sin p_j)": {
            "pdom_base": 0.65, "p_cpt_all": 0.90, "p_cpt_not": 0.10,
            "slip_fixed": 0.10, "guess_fixed": 0.25,
            "desc": "Prior 0.65 | CPT 0.90/0.10 | Ruido fijo (s=0.10, g=0.25)"
        },
        "5. Muy Restrictivo": {
            "pdom_base": 0.65, "p_cpt_all": 0.95, "p_cpt_not": 0.05, 
            "slip_fixed": None, "guess_fixed": None,
            "desc": "Prior 0.65 | CPT 0.95/0.05 | Máximo acoplamiento DAG (p_j)"
        }
    }

    print(f"\n=== ANÁLISIS DE SENSIBILIDAD ({len(seeds)} SEMILLAS DE SIMULACIÓN) ===")
    # Contenedor para almacenar las métricas de todas las ejecuciones [semilla x escenario]
    registros_totales = []

    # BUCLE PRINCIPAL (MUESTRAS SINTÉTICAS INDEPENDIENTES)
    for s_idx, seed in enumerate(seeds):
        print(f"\n=== SEMILLA {s_idx+1}/{len(seeds)} (seed={seed}) ===")
        
        # Generar respuestas y ground truth en memoria para cada semilla
        responses_sim, alpha_gt, q_mat = generate_synthetic_data_byexam(
            n_students=300, seed=seed, output_dir=None)
        
        # Evaluación secuencial por escenario hiperparamétrico definido
        for nombre_escenario, params in escenarios.items():
            # Inferencia predictiva y de perfiles (sin baselines ni archivos a disco)
            res_df, dag_cont, dag_bin, nodag_cont, nodag_bin, res_alpha_df = evaluate_metrics_and_predict(
                responses_input=responses_sim,
                alpha_input=alpha_gt,
                seed=seed,
                pdom_base=params.get("pdom_base", 0.65),
                p_cpt_all_parents=params.get("p_cpt_all", 0.85),
                p_cpt_not_all_parents=params.get("p_cpt_not", 0.15),
                slip_fixed=params.get("slip_fixed", None),
                guess_fixed=params.get("guess_fixed", None),
                output_csv=f"temp_val_{seed}.csv",
                output_alpha_csv=f"temp_alpha_{seed}.csv",
                save_profiles=False, eval_baselines=False
            )

            # Evaluar incoherencias lógicas en memoria
            res_inc = evaluate_logic_inconsistencies(
                file_gt=alpha_gt,
                pred_dag_input=dag_bin,
                pred_nodag_input=nodag_bin,
                output_csv=f"temp_inc_{seed}.csv"
            )

            # Extracción de indicadores clave del Modelo DAG propuesto (Sonda M=5 (20% examen), Alpha y Coherencia)
            m5_row = res_df[(res_df['Modelo'] == 'DINA-AHM (propuesto)') & (res_df['Sonda (M)'].str.contains('M=5'))].iloc[0]
            alpha_row = res_alpha_df[res_alpha_df['Modelo'] == 'DINA-AHM (propuesto)'].iloc[0]
            inc_row = res_inc[res_inc['Modelo'] == 'DINA-AHM (propuesto)'].iloc[0]

            # Limpieza del porcentaje de incoherencias para tratamiento numérico
            inc_pct_num = float(str(inc_row['Inconsistentes (%)']).replace('%', ''))

            registros_totales.append({
                "Semilla": seed,
                "Escenario": nombre_escenario,
                "Brier_X": float(m5_row['Brier Score']),
                "AUC_X": float(m5_row['AUC-ROC']),
                "Accuracy_X": float(m5_row['Accuracy']),
                "Brier_Alpha": float(alpha_row['Brier Score']),
                "AUC_Alpha": float(alpha_row['AUC-ROC']),
                "Accuracy_Alpha": float(alpha_row['Accuracy']),
                "Inconsistentes_Pct": inc_pct_num,
                "Inconsistencias_Estudiante": float(inc_row['Inconsistencias por estudiante'])
            })

    # Agregación estadística (media y desviación típica)
    df_raw = pd.DataFrame(registros_totales)
    
    resumen_mc = []
    for nombre_escenario, params in escenarios.items():
        sub = df_raw[df_raw['Escenario'] == nombre_escenario]
        
        resumen_mc.append({
            "Escenario": nombre_escenario,
            "Brier (X) ↓": f"{sub['Brier_X'].mean():.3f} ± {sub['Brier_X'].std():.3f}",
            "AUC (X) ↑": f"{sub['AUC_X'].mean():.3f} ± {sub['AUC_X'].std():.3f}",
            "Accuracy (X) ↑": f"{sub['Accuracy_X'].mean():.3f} ± {sub['Accuracy_X'].std():.3f}",
            "Brier (α) ↓": f"{sub['Brier_Alpha'].mean():.3f} ± {sub['Brier_Alpha'].std():.3f}",
            "AUC (α) ↑": f"{sub['AUC_Alpha'].mean():.3f} ± {sub['AUC_Alpha'].std():.3f}",
            "Accuracy (α) ↑": f"{sub['Accuracy_Alpha'].mean():.3f} ± {sub['Accuracy_Alpha'].std():.3f}",
            "Inconsistentes (%)": f"{sub['Inconsistentes_Pct'].mean():.2f}% ± {sub['Inconsistentes_Pct'].std():.2f}%",
            "Inconsistencias / Est": f"{sub['Inconsistencias_Estudiante'].mean():.2f} ± {sub['Inconsistencias_Estudiante'].std():.2f}",
            "Configuración": params["desc"]
        })

    # Guardado y volcado de resultados formateados
    df_final_mc = pd.DataFrame(resumen_mc)
    df_final_mc.to_csv("resultados_analisis_sensibilidad.csv", index=False, encoding="utf-8")

    print(f"\n=== TABLA CONSOLIDADA (PROMEDIO SOBRE {len(seeds)} SEMILLAS SINTÉTICAS) ===")
    print(df_final_mc.to_string(index=False))
    print("==========================================================================================\n")

    return df_final_mc

if __name__ == '__main__':
    run_sensitivity()
