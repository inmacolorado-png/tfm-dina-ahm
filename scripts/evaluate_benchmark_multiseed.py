"""
    EVALUACIÓN BENCHMARK EN 10 PARTICIONES ALEATORIAS 70 TRAIN/30 TEST (TFM IA ICL)
    --------------------------------------------------------------------------------
    Propósito:
        Evaluar la estabilidad del Modelo DAG propuesto frente a las 3 baselines
        (Dificultad empírica, TRI Rasch 1PL y DINA sin DAG) a través de N particiones
        aleatorias independientes 70% Train / 30% Test.

    Exportación:
        - CSV resumen manifiesto (X): 'resultados_benchmark_10semillas_70_30_X.csv'
        - CSV resumen latente (alpha): 'resultados_benchmark_10semillas_70_30_alpha.csv'
        - CSV registros (X): 'resultados_benchmark_10semillas_raw_X.csv'
        - CSV registros (alpha): 'resultados_benchmark_10semillas_raw_alpha.csv'
"""

import os
import pandas as pd
import numpy as np

# Importamos el módulo de evaluación 
from evaluate_metric_prediction import evaluate_metrics_and_predict

def run_benchmark_multiseed(
    seeds: list[int] | None = None,
    output_x_csv: str = "resultados_benchmark_10semillas_70_30_X.csv",
    output_alpha_csv: str = "resultados_benchmark_10semillas_70_30_alpha.csv",
    output_raw_x_csv: str = "resultados_benchmark_10semillas_raw_X.csv",
    output_raw_alpha_csv: str = "resultados_benchmark_10semillas_raw_alpha.csv"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Ejecuta el benchmark completo sobre N semillas de partición Train/Test,
    guarda los registros por semilla y calcula las tablas agregadas (μ ± σ).

    Args:
        seeds (list[int], optional): Lista de semillas para las particiones 70/30. Defaults to 10 semillas.
        output_x_csv (str, optional): CSV de salida con medias y desviaciones típicas para ítems (X).
        output_alpha_csv (str, optional): CSV de salida con medias y desviaciones típicas para conceptos (alpha).
        output_raw_x_csv (str, optional): CSV de salida con ejecuciones individuales por semilla en ítems (X).
        output_raw_alpha_csv (str, optional): CSV de salida con ejecuciones individuales por semilla en conceptos (alpha).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            - df_x_final: Tabla agregada con μ ± σ en ítems (X).
            - df_alpha_final: Tabla agregada con μ ± σ en conceptos (alpha).
            - df_x_raw: DataFrame con los registros por semilla en ítems (X).
            - df_alpha_raw: DataFrame con los registros por semilla en conceptos (alpha).
    """

    registros_x = []
    registros_alpha = []
    
    if seeds is None: seeds = list(range(42, 52))
    print(f"\n=== VALIDACIÓN BENCHMARK MULTI-SEMILLA ({len(seeds)} PARTICIONES 70/30) ===")

    # BUCLE DE EVALUACIÓN MULTI-SEMILLA SOBRE PARTICIONES TRAIN/TEST
    for s_idx, seed in enumerate(seeds):
        print(f"\n=== PARTICIÓN TRAIN/TEST {s_idx+1}/{len(seeds)} (seed={seed}) ===")
        
        # Invocación con eval_baselines=True para evaluar el Modelo DAG y las 3 Baselines
        res_df, _, _, _, _, res_alpha_df = evaluate_metrics_and_predict(
            seed=seed, p_cpt_all_parents=0.85, p_cpt_not_all_parents=0.15,
            eval_baselines=True, save_profiles=False)

        # Métricas de ítems (X) por cada sonda M y modelo
        for _, row in res_df.iterrows():
            registros_x.append({
                "Semilla": seed,
                "Sonda (M)": row["Sonda (M)"],
                "Modelo": row["Modelo"],
                "Brier": float(row["Brier Score"]),
                "AUC": float(row["AUC-ROC"]),
                "Accuracy": float(row["Accuracy"]),
                "F1": float(row["F1-Score"]),
                "LogLoss": float(row["Log-Loss"])
            })

        # Métricas de recuperación latente (Alpha) si existen
        if res_alpha_df is not None and not res_alpha_df.empty:
            for _, row in res_alpha_df.iterrows():
                if row["Brier Score"] != "N/A":
                    registros_alpha.append({
                        "Semilla": seed,
                        "Modelo": row["Modelo"],
                        "Brier": float(row["Brier Score"]),
                        "AUC": float(row["AUC-ROC"]),
                        "Accuracy": float(row["Accuracy"]),
                        "F1": float(row["F1-Score"]),
                        "LogLoss": float(row["Log-Loss"])
                    })

    # EXPORTACIÓN DE REGISTROS POR SEMILLA
    # =========================================================================
    df_x_raw = pd.DataFrame(registros_x)
    df_x_raw.to_csv(output_raw_x_csv, index=False, encoding="utf-8")

    df_alpha_raw = pd.DataFrame(registros_alpha) if registros_alpha else pd.DataFrame()
    if not df_alpha_raw.empty:
        df_alpha_raw.to_csv(output_raw_alpha_csv, index=False, encoding="utf-8")

     # AGREGACIÓN ESTADÍSTICA (Nivel manifiesto X: ítems)
    # =========================================================================
    resumen_x = []
    for (sonda, modelo), grp in df_x_raw.groupby(["Sonda (M)", "Modelo"], sort=False):
        resumen_x.append({
            "Sonda (M)": sonda,
            "Modelo": modelo,
            "Brier Score ↓": f"{grp['Brier'].mean():.3f} ± {grp['Brier'].std():.3f}",
            "AUC-ROC ↑": f"{grp['AUC'].mean():.3f} ± {grp['AUC'].std():.3f}",
            "Accuracy ↑": f"{grp['Accuracy'].mean():.3f} ± {grp['Accuracy'].std():.3f}",
            "F1-Score ↑": f"{grp['F1'].mean():.3f} ± {grp['F1'].std():.3f}",
            "Log-Loss ↓": f"{grp['LogLoss'].mean():.3f} ± {grp['LogLoss'].std():.3f}"
        })

    df_x_final = pd.DataFrame(resumen_x)
    df_x_final.to_csv(output_x_csv, index=False, encoding="utf-8")

     # AGREGACIÓN ESTADÍSTICA (Nivel latente α: perfiles de conceptos)
    # =========================================================================
    df_alpha_final = pd.DataFrame()
    if not df_alpha_raw.empty:
        resumen_alpha = []
        for modelo, grp in df_alpha_raw.groupby("Modelo", sort=False):
            resumen_alpha.append({
                "Modelo": modelo,
                "Brier (α) ↓": f"{grp['Brier'].mean():.3f} ± {grp['Brier'].std():.3f}",
                "AUC (α) ↑": f"{grp['AUC'].mean():.3f} ± {grp['AUC'].std():.3f}",
                "Accuracy (α) ↑": f"{grp['Accuracy'].mean():.3f} ± {grp['Accuracy'].std():.3f}",
                "F1-Score (α) ↑": f"{grp['F1'].mean():.3f} ± {grp['F1'].std():.3f}",
                "Log-Loss (α) ↓": f"{grp['LogLoss'].mean():.3f} ± {grp['LogLoss'].std():.3f}"
            })

        df_alpha_final = pd.DataFrame(resumen_alpha)
        df_alpha_final.to_csv(output_alpha_csv, index=False, encoding="utf-8")

    # PRESENTACIÓN DE RESULTADOS EN CONSOLA
    # =========================================================================
    print(f"\n=== BENCHMARK MANIFIESTO (X): PROMEDIO SOBRE {len(seeds)} PARTICIONES TRAIN/TEST (70/30) ===")
    print(df_x_final.to_string(index=False))

    if not df_alpha_final.empty:
        print(f"\n=== BENCHMARK LATENTE (α): RECUPERACIÓN DE CONCEPTOS SOBRE {len(seeds)} PARTICIONES ===")
        print(df_alpha_final.to_string(index=False))

    return df_x_final, df_alpha_final, df_x_raw, df_alpha_raw

if __name__ == '__main__':
    run_benchmark_multiseed()