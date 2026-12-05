"""
Módulo de Funciones Auxiliares y Soporte Ecosistémico (utils.py)  (TFM IA ICL)
--------------------------------------------------------------------------------
Este módulo proporciona utilidades transversales para la gestión de rutas
    en la estructura de carpetas del proyecto y funciones matemáticas elementales
    utilizadas en los módulos de simulación, inferencia y evaluación.

Funciones incluidas:
    - find_file: Localización heurística y resolución de rutas de archivos de datos.
    - scipy_sigmoid: Función logística sigmoide para transformaciones probabilísticas.
"""


import os
import numpy as np
import pandas as pd
#
def find_file(filename):
    """
    Localiza la ruta física de un archivo de datos dentro de la jerarquía del proyecto.

    Recorre de forma secuencial una lista priorizada de rutas candidatas (directorio
    de trabajo actual, carpeta de ejecución del script, subdirectorios 'datasets' y
    'results', y niveles superiores del repositorio) y devuelve la primera coincidencia válida.

    Args:
        filename (str): Nombre o ruta relativa del archivo objetivo (ej. 'concept.csv').

    Returns:
        str: Ruta absoluta o relativa válida donde se encuentra el archivo.

    Raises:
        FileNotFoundError: Si el archivo no es localizado en ninguna de las ubicaciones.

    Example:
        >>> from utils import find_file
        >>> ruta_conceptos = find_file("concept.csv")
    """
    current_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
    
    candidates = [
        filename,                                               # En la carpeta actual
        os.path.join(current_dir, filename),                    # Junto al script
        os.path.join(current_dir, 'datasets', filename),        # En una subcarpeta datasets
        os.path.join(current_dir, '..', filename),              # Un nivel arriba (raíz del proyecto)
        os.path.join(current_dir, '..', 'datasets', filename),  # En la carpeta datasets (un nivel arriba)
        os.path.join(current_dir, '..', 'results', filename),   # En la carpeta results (un nivel arriba)
        os.path.join(current_dir, '..', 'datasets', 'EstadII_Psico_simulado', filename),
        os.path.join(current_dir, '..', 'datasets', 'EstadII_Psico_tratado', filename)
    ]
    for path in candidates:
        if os.path.exists(path):
            return path           
    raise FileNotFoundError(f"No se encontró el archivo: {filename}. Revisa si está en la carpeta del proyecto.")          

# 
def build_q_matrix(concepts_input='concept.csv', items_input='item_dag.csv', output_dir=None) -> pd.DataFrame:
    """
    Construye la Matriz Q binaria (Ítems x Conceptos) a partir de los archivos de configuración.
    Si `output_dir` es None, detecta automáticamente la ubicación física de 'concept.csv' 
    (usualmente la carpeta 'datasets/') y guarda allí la matriz Q generada.
    """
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
    K = len(concepts)
    all_items = q_df['it_cod'].values.tolist()

    # MATRIZ Q relación items x conceptos
    # La inicializamos a ceros
    q_matrix = pd.DataFrame(0, index=all_items, columns=concepts)
    # le pasamos el nombre del índice de tabla
    q_matrix.index.name = "it_cod"

    # Rellenar relaciones manifiestas (1)
    for idx_item, row in q_df.iterrows():
        item = str(row['it_cod']).strip()
        raw_concepts = [c.strip() for c in str(row['concept_cod']).split(',')]
        item_concepts = [c for c in raw_concepts if c in concepts]
        
        for c in item_concepts:
            q_matrix.loc[item, c] = 1

    # Guardamos y devolvemos la matriz   
    if output_dir is None:
        try:
            # Localiza la carpeta donde reside 'concept.csv' para guardar la matriz Q en la misma carpeta
            output_dir = os.path.dirname(find_file('concept.csv'))
        except Exception:
            output_dir = 'datasets'
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        target_path = os.path.join(output_dir, "q_matrix.csv")
        q_matrix.to_csv(target_path, encoding="utf-8")
        print(f" Matriz Q generada y guardada correctamente en: {target_path}")

    return q_matrix

#
def scipy_sigmoid(x):
    """
    Calcula la función logística sigmoide f(x) = 1 / (1 + exp(-x)).

    Mapea cualquier valor real al intervalo abierto (0, 1), utilizada para
    el escalado probabilístico de habilidades en el generador MIRT y modelos TRI.

    Args:
        x (float o numpy.ndarray): Valor escalar o matriz de valores reales (log-odds / logits).

    Returns:
        float o numpy.ndarray: Transformación probabilística en el rango (0, 1).

    Example:
        >>> scipy_sigmoid(0.0)
        0.5
    """
    return 1.0 / (1.0 + np.exp(-x))
