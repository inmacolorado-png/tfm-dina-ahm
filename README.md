# tfm-dina-ahm
## Desarrollo y validación de un motor bayesiano explicable para el diagnóstico de carencias conceptuales en educación universitaria

Repositorio de código fuente asociado al Trabajo de fin de máster (TFM) de **Maria Inmaculada Colorado Lluch** (dirigido por **María Aurora Martínez Rey**) del Máster Universitario en Inteligencia Artificial (UNIR).

## Descripción
El proyecto implementa y evalúa **DINA-AHM**, un motor de diagnóstico cognitivo explicable basado en grafos acíclicos dirigidos (DAG), redes bayesianas en `pgmpy` y la regla conjuntiva *Noisy-AND* del modelo DINA con jerarquía de atributos (AHM), orientado a estimar perfiles latentes de dominio conceptual e identificar inconsistencias lógicas de prerrequisitos en educación universitaria (caso piloto: Estadística II, con 13 conceptos y 274 ítems).

## Estructura del repositorio
- `datasets/`: ficheros de configuración del dominio y datos de entrada (p. ej., `concept.csv`, `item_dag.csv`, matrices/simulaciones).
- `scripts/`: cuaderno principal de orquestación (`00_dina_ahm_master_pipeline.ipynb`), aplicación interactiva en Streamlit (`app.py`) y módulos especializados en Python (`utils.py`, `generate_responses_simulation.py`, `inference_engine_pgmpy.py`, `evaluate_metric_prediction.py`, `evaluate_inconsistencies.py`, `generate_diagnostic_reports.py`, módulos `plot_*.py`, `evaluate_sensitivity.py` y `evaluate_benchmark_multiseed.py`). Además de `requirements.txt` con las librerías necesarias.
- `results/`: salidas generadas por la ejecución general del pipeline (informes, gráficos y tablas de validación). *(Nota: los CSV de los análisis de sensibilidad y validación multi-semilla se generan en `scripts/`).*

## Requisitos
`pip install -r scripts/requirements.txt`
Entorno Python con las librerías utilizadas en el proyecto:
- `numpy`, `pandas`, `scipy`, `scikit-learn`
- `pgmpy`
- `matplotlib`, `seaborn`
- `streamlit`

## Ejecución
1. **Pipeline principal y validación:** abrir y ejecutar secuencialmente `scripts/00_dina_ahm_master_pipeline.ipynb` (con `STOP = False` ejecuta el flujo completo, incluyendo el análisis de sensibilidad y la validación multi-semilla; cambiando a `STOP = True` en la celda de pausa se detiene antes de esos bloques más extensos).
2. **Ejecución aislada de validación:** también es posible ejecutar `evaluate_sensitivity.py` y `evaluate_benchmark_multiseed.py` directamente desde `scripts/` para lanzar por separado el análisis de sensibilidad o el benchmark multi-semilla.
3. **Aplicación interactiva:** ejecutar `streamlit run scripts/app.py` (desde la raíz del proyecto, o `streamlit run app.py` desde dentro de `scripts/`).

## Datos y privacidad
La validación experimental se realiza sobre cohortes simuladas sin datos de carácter personal (sin PII), cumpliendo con los criterios de anonimato y privacidad.
