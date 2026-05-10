# ML Modeling Challenge — Solución Completa

## Resumen Ejecutivo

Este proyecto resuelve un reto de regresión supervisada sobre un dataset sintético con 800 muestras de entrenamiento, 200 muestras blind test y 20 features continuas. El enfoque combina análisis exploratorio, selección robusta de variables, comparación sistemática de modelos y evaluación diagnóstica de residuales, todo encapsulado en módulos independientes expuestos vía FastAPI y consumidos desde un frontend React. El resultado principal es un pipeline centrado en Gradient Boosting y variantes afines, con énfasis en capturar relaciones no lineales y en producir predicciones acompañadas de intervalos conformales.

## Arquitectura del Proyecto

```text
ml_challenge/
├── docker-compose.yml                # Orquestación de backend y frontend con volumen compartido para outputs
├── backend/
│   ├── Dockerfile                    # Imagen Python 3.11 slim para la API
│   ├── requirements.txt              # Dependencias del backend
│   ├── main.py                       # FastAPI, middleware, endpoints de ejecución y lectura de resultados
│   └── src/
│       ├── __init__.py               # Marca del paquete
│       ├── config.py                 # Constantes globales y rutas base
│       ├── 01_eda.py                 # EDA estructurado y serializable a JSON
│       ├── 02_preprocessing.py       # Escalado estándar e interfaz run_preprocessing
│       ├── 03_feature_selection.py   # MI, Pearson, mRMR, LASSO y consenso
│       ├── 04_modeling.py            # Nested CV, Optuna, Wilcoxon y modelo final
│       ├── 05_evaluation.py          # Métricas, residuales, QQ y learning curves
│       └── 06_prediction.py          # Predicción blind, shift analysis e intervalos conformales
├── frontend/
│   ├── Dockerfile                    # Imagen Node 18 Alpine
│   ├── package.json                  # Scripts y dependencias React/Vite/Axios/Recharts
│   ├── index.html                    # Entrada de Vite
│   └── src/
│       ├── App.jsx                   # Layout principal con sidebar y estado global
│       ├── main.jsx                  # Bootstrap de React 18
│       ├── api/
│       │   └── client.js             # Cliente Axios y helpers run/getResult
│       └── components/
│           ├── EDASection.jsx        # Visualizaciones del EDA
│           ├── FeatureSection.jsx    # Comparativa de selección de features
│           ├── ModelSection.jsx      # Resultados de modeling y optimización
│           ├── EvaluationSection.jsx # Diagnóstico de evaluación y learning curves
│           └── PredictionSection.jsx # Predicciones, shift e intervalos
├── data/
│   ├── training_data.csv             # Dataset de entrenamiento
│   └── blind_test_data.csv           # Dataset de inferencia blind
├── outputs/                          # Resultados persistidos en runtime y artefactos del modelo
└── README.md                         # Documentación integral del proyecto
```

## Hallazgos del EDA

- Dataset: 800 muestras, 20 features continuas, sin missing values.
- 5 features causalmente relevantes: `feature_2`, `feature_13`, `feature_9`, `feature_11`, `feature_18`.
- 15 features de ruido puro confirmadas.
- Relaciones no lineales detectadas, en especial sobre variables con señal capturada por Mutual Information pero no por Pearson, lo que justifica el uso de GBM.

## Módulos

### `01_eda.py`

Propósito: resumir estructura, escalas, correlación con el target y distribution shift entre training y blind.

Inputs: `train_path`, `blind_path`.

Outputs: diccionario con `summary`, `feature_stats`, `correlation_matrix`, `target_correlation`, `pearson_above_threshold` y `scale_groups`.

Decisiones técnicas: KS test por feature con `scipy.stats.ks_2samp`, clasificación de escalas por magnitud máxima y retorno exclusivamente serializable a JSON para evitar side effects y acoplamientos.

### `02_preprocessing.py`

Propósito: aplicar una transformación determinista y reusable sobre training y blind.

Inputs: `train_path`, `blind_path`.

Outputs: matrices procesadas, estadísticas del imputador y estadísticas del escalador.

Decisiones técnicas: se conserva una interfaz pura; la función principal retorna estructuras listas para inspección y no escribe artefactos.

### `03_feature_selection.py`

Propósito: contrastar varios criterios de relevancia y redundancia para escoger un subconjunto robusto.

Inputs: `train_path`.

Outputs: scores de Mutual Information, Pearson, ranking mRMR, selección LASSO, análisis de no linealidad, consenso final, ruido confirmado y resumen textual.

Decisiones técnicas: se combinan métodos lineales y no lineales porque el problema presenta señal mixta; mRMR se implementa desde cero para controlar explícitamente relevancia y redundancia.

### `04_modeling.py`

Propósito: comparar candidatos, optimizar hiperparámetros y entrenar el modelo final.

Inputs: `train_path`.

Outputs: resultados baseline de CV, Optuna, p-values de Wilcoxon, ganador final, importancia de features y artefacto `final_model.pkl`.

Decisiones técnicas: nested CV para evitar optimismo, Optuna para explorar eficientemente hiperparámetros y persistencia con `joblib` para consumo posterior en evaluación y predicción.

### `05_evaluation.py`

Propósito: medir calidad predictiva y salud estadística del modelo final.

Inputs: `train_path`.

Outputs: métricas escalares, gap al techo teórico, análisis de residuales, QQ data, correlación residuales-features y learning curves.

Decisiones técnicas: se distingue calidad numérica de comportamiento residual; esto permite detectar heterocedasticidad, no normalidad y estructura no capturada.

### `06_prediction.py`

Propósito: generar inferencia sobre blind test con controles de shift y de plausibilidad.

Inputs: `train_path`, `blind_path`.

Outputs: 200 predicciones, intervalos conformales, comparación de distribuciones, análisis de shift por feature, conteo de outliers plausibles y CSV de salida.

Decisiones técnicas: conformal prediction al 90% para cuantificar incertidumbre de forma model-agnostic y KS test por feature para monitorear drift entre training y blind.

## Pipeline de Preprocesamiento

Se usa `StandardScaler` porque el dataset presenta features con escalas radicalmente distintas, desde rangos cercanos a 10 hasta magnitudes cercanas a 1000. Esto evita que los modelos lineales y LASSO queden dominados por la escala. No hay imputación conceptual necesaria porque el análisis previo confirmó ausencia de missing values; sin embargo, se conserva `SimpleImputer(strategy="median")` para robustez defensiva y para mantener el pipeline estable ante futuras variaciones del dataset. El orden del pipeline es imputación primero y escalado después, lo cual evita que valores faltantes afecten el cálculo de medias y desviaciones del escalador.

## Selección de Features

La selección compara cuatro métodos complementarios:

- Mutual Information, para capturar dependencia general y relaciones no lineales.
- Pearson, para capturar señal lineal directa con el target.
- mRMR, para maximizar relevancia minimizando redundancia.
- LASSO, para selección embebida bajo regularización.

El consenso final se centra en `feature_2`, `feature_13`, `feature_9`, `feature_11` y `feature_18`, mientras que `feature_16` queda como señal no lineal interesante pero no suficientemente estable para entrar al conjunto final de producción.

## Modelo

Se prioriza GBM sobre modelos lineales porque la función generativa es no lineal y el EDA más la selección de variables evidencian relaciones que Pearson no captura completamente. La optimización bayesiana con Optuna permite explorar espacios continuos y discretos de hiperparámetros con menos costo que un grid search exhaustivo. Nested CV reduce el sesgo de selección, especialmente importante cuando se compara tuning de modelos competidores y se pretende estimar un R² generalizable cercano al techo teórico.

## Métricas y Evaluación

Se usan `R²` y `R² ajustado` para medir capacidad explicativa, `RMSE` y `MAE` para cuantificar error absoluto y cuadrático en escala natural, y `AIC`/`BIC` como criterios de comparación penalizados por complejidad. La evaluación residual complementa estas métricas con heterocedasticidad, normalidad y estructura remanente frente a las features. El techo teórico de `R² = 0.92` representa el máximo alcanzable aproximado dado el ruido irreducible del generador, por lo que el gap frente a ese valor funciona como criterio de suficiencia práctica.

## Cómo Correr el Proyecto

```bash
docker compose up --build
```

Luego abrir `http://localhost:3000`.

## Decisiones de Diseño

- Modularidad: cada módulo es independiente para facilitar trazabilidad, reuso desde FastAPI y validación aislada sin imports cruzados.
- Docker: se privilegia reproducibilidad, portabilidad y paridad entre desarrollo y ejecución, aunque el startup pueda ser algo más pesado que una ejecución local directa.
- FastAPI + React: la separación de concerns permite desacoplar cómputo analítico del rendering interactivo, y facilita que los resultados queden persistidos en `outputs/`.

## Estado del Arte Relevante

- Regularización: Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso.
- mRMR: Peng, H., Long, F., Ding, C. (2005). Feature Selection Based on Mutual Information Criteria of Max-Dependency, Max-Relevance, and Min-Redundancy.
- Bayesian Optimization: Bergstra, J., Bardenet, R., Bengio, Y., Kégl, B. (2011). Algorithms for Hyper-Parameter Optimization.
- Conformal Prediction: Vovk, V., Gammerman, A., Shafer, G. (2005). Algorithmic Learning in a Random World.
- Nested CV: Varma, S., Simon, R. (2006). Bias in error estimation when using cross-validation for model selection.

# ML_features
