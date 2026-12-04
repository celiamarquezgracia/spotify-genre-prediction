# Clasificación Multiclase de Géneros Musicales en Spotify con Apache Spark

Proyecto de procesamiento distribuido y aprendizaje automático escalable desarrollado en **PySpark 4.2.1** sobre un catálogo masivo de más de **1,18 millones de pistas musicales** de Spotify, con el objetivo de predecir el género musical principal (`genre_l1`, 17 categorías) a partir de propiedades acústicas, rítmicas y temporales.

---

## Origen de los Datos (Dataset)

* **Fuente:** Conjunto de datos público de pistas musicales de Spotify (`spotify_full.csv`), obtenido a través de **https://www.kaggle.com/datasets/amith1707/spotify-music-features-dataset**.
* **Dimensiones originales:** **1.182.354 registros** y **83 columnas** (incluyendo metadatos de artistas, identificadores, etiquetas jerárquicas de género y métricas de audio extraídas de la API de Spotify).
* **Nota sobre almacenamiento:** Debido al tamaño del archivo original y del fichero procesado en Parquet, el directorio `data/` está excluido del control de versiones mediante `.gitignore` para mantener el repositorio ligero y reproducible.

---

## Estructura del Repositorio

```text
├── data/                        # Datos crudos y limpios en Parquet (excluidos en .gitignore)
├── notebooks/
│   ├── 01_eda_y_etl.ipynb       # Exploración, limpieza, selección de variables y StringIndexer
│   └── 02_modelado_ml.ipynb     # VectorAssembler, StandardScaler, entrenamiento y diagnóstico de errores
├── results/
│   ├── 01_distribucion_generos.png
│   ├── 02_feature_importance.png
│   └── 03_recall_por_genero.png
├── .gitignore
└── README.md
```

---

## Pipeline de Datos y Metodología

1. **Ingesta y Limpieza (`01_eda_y_etl.ipynb`):**
   * Carga de **1.182.354 registros** y **83 columnas** en Spark (`local[*]`, 8 GB driver).
   * Eliminación de **18.090 registros** sin etiquetar (`Unknown`), conservando **1.164.264 pistas válidas** distribuidas en **17 géneros musicales**.
   * Selección de **12 variables predictoras** (`danceability`, `energy`, `key`, `loudness`, `mode`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `release_year`), descartando identificadores y subgéneros (`genre_l2`, `genre_raw`) para evitar fuga de datos (*data leakage*).
   * Codificación de la variable objetivo con `StringIndexer` (`0` a `16`) y persistencia optimizada en formato **Parquet**.

2. **Ingeniería de Características y Modelado (`02_modelado_ml.ipynb`):**
   * Ensamblado vectorial mediante `VectorAssembler` y estandarización con `StandardScaler` ($\mu = 0, \sigma = 1$).
   * Partición reproducible en **80% entrenamiento (931.503 canciones)** y **20% prueba (232.761 canciones)** con caché en memoria.
   * Comparativa entre **Regresión Logística Multinomial** y **Random Forest Classifier** (`numTrees=30`, `maxDepth=8`).

---

## Resultados Principales

| Modelo | Tiempo de Entrenamiento | Accuracy (%) | Weighted F1-Score | Weighted Precision | Weighted Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Multinomial)** | 30,34 s | 38,44% | 0,3165 | 0,3140 | 0,3844 |
| **Random Forest (30 árboles, prof. 8)** | 56,35 s | **41,99%** | **0,3545** | **0,3756** | **0,4199** |

### Hallazgos Clave
* **Dominio de atributos acústicos:** `acousticness` (25,59%), `instrumentalness` (23,84%) y `danceability` (18,58%) concentran el **68,01%** de la capacidad discriminante del modelo Random Forest, mientras que las variables armónicas (`key` y `mode`) aportan menos del 0,2%.
* **Impacto del desbalanceo de clases:** El modelo alcanza altas tasas de acierto en géneros mayoritarios o acústicamente distintivos como **Electronic (80,28%)**, **Metal (63,44%)**, **Latin (60,68%)** y **Classical (43,60%)**, pero colapsa (`Recall = 0%`) en seis géneros minoritarios (*R&B*, *Gospel*, *Blues*, *Country*, *Soundtrack* y *Jazz*), absorbidos por clases vecinas más frecuentes al carecer de pesos de clase o información espectral de audio.

![Distribución de Géneros](results/01_distribucion_generos.png)
![Importancia de Variables](results/02_feature_importance.png)
![Recall por Género](results/03_recall_por_genero.png)

---

## Líneas Futuras y Mejoras Propuestas

El diagnóstico por clase demuestra que el principal cuello de botella del modelo actual no es el volumen de datos, sino el **severo desbalanceo entre géneros** (26,4% *Electronic* frente a <1,4% *Jazz* o *Soundtrack*) y la limitación de representar cada pista únicamente mediante 12 variables escalares. Para dar continuidad al proyecto y mejorar el *Macro F1-Score* en futuras iteraciones, se proponen cuatro líneas de trabajo:

1. **Mitigación del desbalanceo de clases:**
   * **Ponderación inversa por frecuencia (`weightCol`):** Asignar mayores pesos de penalización a los géneros minoritarios durante el entrenamiento en `pyspark.ml` para evitar que el modelo los ignore.
   * **Remuestreo estratificado (*Undersampling / Oversampling*):** Aplicar submuestreo controlado sobre las clases dominantes (*Electronic*, *Rock*, *Pop*) o generación sintética de ejemplos en el espacio vectorial.
2. **Optimización de hiperparámetros y modelos más profundos:**
   * Evaluar árboles de mayor profundidad (`maxDepth=12–16`) y mayor número de estimadores (`numTrees=100`) mediante validación cruzada (`CrossValidator`), así como algoritmos de *Gradient Boosting* distribuido (como **XGBoost on Spark** o **LightGBM via SynapseML**).
3. **Ingeniería de características (*Feature Engineering*):**
   * Crear interacciones no lineales explícitas entre las variables más discriminantes (por ejemplo, ratios entre `acousticness`, `instrumentalness` y `energy`) y agrupar los 17 géneros en macrocategorías musicales más equilibradas.
4. **Incorporación de datos multimodales:**
   * Enriquecer las 12 métricas acústicas tabulares con *embeddings* extraídos de las letras de las canciones (NLP) o espectrogramas de audio (Mel-spectrograms) para desambiguar géneros acústicamente cercanos como *Pop*, *R&B*, *Soul* y *Latin*.

---

## Cómo Reproducir el Proyecto

1. Clonar el repositorio:
   ```bash
   git clone <URL-DE-TU-REPOSITORIO>
   cd <NOMBRE-DEL-REPOSITORIO>
   ```
2. Descargar `spotify_full.csv` desde la fuente original y guardarlo dentro de la carpeta `data/`.
3. Ejecutar en orden los cuadernos ubicados en `notebooks/` utilizando un entorno con **Python 3.13** y **PySpark 4.2.1**:
   * `01_eda_y_etl.ipynb` genera el archivo depurado `data/spotify_clean.parquet`.
   * `02_modelado_ml.ipynb` entrena los modelos, realiza el análisis de errores y guarda las gráficas en `results/`.

---

## Stack Tecnológico

* **Motor Big Data:** Apache Spark 4.2.1 (PySpark SQL & MLlib)
* **Entorno Python:** Conda (`Spark421`), Python 3.13, Pandas, PyArrow, Matplotlib
* **Control de Versiones:** Git & GitHub (flujo basado en ramas `feature/*`)