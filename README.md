plat-bigdata
==============================

Tarea 2 Plataformas de Big Data para Data Science - MIA UC 2026

Project Organization
------------

    ├── LICENSE
    ├── Makefile           <- Makefile with commands like `make data` or `make train`
    ├── README.md          <- The top-level README for developers using this project.
    ├── data
    │   ├── external       <- Data from third party sources.
    │   ├── interim        <- Intermediate data that has been transformed.
    │   ├── processed      <- The final, canonical data sets for modeling.
    │   └── raw            <- The original, immutable data dump.
    │
    ├── docs               <- A default Sphinx project; see sphinx-doc.org for details
    │
    ├── models             <- Trained and serialized models, model predictions, or model summaries
    │
    ├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
    │                         the creator's initials, and a short `-` delimited description, e.g.
    │                         `1.0-jqp-initial-data-exploration`.
    │
    ├── references         <- Data dictionaries, manuals, and all other explanatory materials.
    │
    ├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
    │   └── figures        <- Generated graphics and figures to be used in reporting
    │
    ├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
    │                         generated with `pip freeze > requirements.txt`
    │
    ├── setup.py           <- makes project pip installable (pip install -e .) so src can be imported
    ├── src                <- Source code for use in this project.
    │   ├── __init__.py    <- Makes src a Python module
    │   │
    │   ├── data           <- Scripts to download or generate data
    │   │
    │   ├── features       <- Scripts to turn raw data into features for modeling
    │   │
    │   ├── models         <- Scripts to train models and then use trained models to make
    │   │   │                 predictions
    │   │   ├── predict_model.py
    │   │   └── train_model.py
    │   │
    │   └── visualization  <- Scripts to create exploratory and results oriented visualizations
    │       └── visualize.py
    │
    └── tox.ini            <- tox file with settings for running tox; see tox.readthedocs.io

# 🛠️ Análisis de Supervivencia: Optimización de Bombas Industriales

Este repositorio contiene un pipeline profesional de **Survival Analysis** diseñado para predecir el tiempo de falla en componentes críticos. El proyecto implementa múltiples familias de modelos (AFT y Cox) con un sistema de seguimiento de experimentos mediante **MLflow** y despliegue contenedorizado con **Docker**.

## 📊 Resumen del Proyecto

El objetivo es modelar la confiabilidad de bombas industriales basándose en variables operativas y mantenimientos. Tras la experimentación, se seleccionó un modelo basado en su capacidad predictiva y ajuste estadístico.

### Resultados Clave:
* **Modelo Seleccionado:** AFT Log-Normal (por su robustez frente a Weibull y Log-Logistic).
* **Métrica de Desempeño:** C-index de **0.675** en el set de prueba.
* **Trazabilidad:** Cada modelo registrado incluye su propio objeto de escalado (`scaler.pkl`) para asegurar la consistencia en la inferencia.

---

## 🏗️ Estructura del Proyecto

El código sigue una arquitectura modular para facilitar el mantenimiento y la escalabilidad:

* `src/data_prep.py`: Carga de datos desde Excel, limpieza y transformación mediante `StandardScaler`.
* `src/train_aft.py`: Entrenamiento de la familia AFT (Log-Normal, Weibull, Log-Logistic).
* `src/train_penalized.py`: Modelos de Cox PH (Base y Reducido) y regularización (Lasso y Elastic Net).
* `src/utils.py`: Utilidades para la persistencia de artefactos binarios en MLflow.
* `main.py`: Orquestador principal que ejecuta el pipeline completo.

---

## 🚀 Guía de Uso

### Requisitos Previos
* [Docker Desktop](https://www.docker.com/products/docker-desktop/) instalado y en ejecución.

### Ejecución con Docker (Recomendado)
Para evitar conflictos de librerías y asegurar la reproducibilidad, el proyecto está totalmente dockerizado:

1.  **Construir la imagen:**
    ```bash
    docker build -t bombas-survival .
    ```

2.  **Correr el contenedor:**
    ```bash
    docker run -p 5050:5050 bombas-survival
    ```

3.  **Ver resultados:**
    Una vez que el pipeline termine el entrenamiento, abre tu navegador en:
    [http://localhost:5050](http://localhost:5050)

### Ejecución en Local
1.  Crear entorno virtual: `python -m venv venv && source venv/bin/activate`
2.  Instalar dependencias: `pip install -r requirements.txt`
3.  Ejecutar: `python main.py`
4.  Lanzar UI: `mlflow ui --port 5050`

---

## 🧪 Comparación de Experimentos

Dentro de la interfaz de **MLflow** podrás visualizar y comparar:
* **Métricas de Ajuste:** AIC y Partial AIC para cada configuración.
* **Métricas Predictivas:** C-index (Índice de Concordancia).
* **Artefactos:** Descarga directa de los archivos `.pkl` del modelo y el scaler para despliegue.



--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
