from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import probplot, shapiro
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, learning_curve, train_test_split


RANDOM_STATE = 42
TARGET_COL = "target"
THEORETICAL_CEILING = 0.92
TOP_FEATURES = ["feature_2", "feature_13", "feature_9", "feature_11", "feature_18"]


def _obtener_project_root() -> Path:
    """
    Resuelve la raíz del proyecto sin depender de imports cruzados.
    """
    archivo_actual = Path(__file__).resolve()
    if archivo_actual.parents[1].name == "backend":
        return archivo_actual.parents[2]
    return archivo_actual.parents[1]


def _obtener_outputs_path() -> Path:
    """
    Prioriza el volumen compartido de Docker y, si no existe, usa outputs local.
    """
    ruta_outputs_docker = Path("/outputs")
    if ruta_outputs_docker.exists():
        return ruta_outputs_docker
    return _obtener_project_root() / "outputs"


def _cargar_training_desde_csv(train_path: str | Path) -> pd.DataFrame:
    """
    Carga el dataset de training desde disco y valida que exista.
    """
    ruta_training = Path(train_path)
    if not ruta_training.exists():
        raise FileNotFoundError(
            f"No existe el archivo de training en la ruta indicada: {ruta_training}"
        )

    return pd.read_csv(ruta_training)


def _cargar_modelo_final() -> object:
    """
    Carga el modelo final entrenado desde outputs/final_model.pkl.
    """
    ruta_modelo = _obtener_outputs_path() / "final_model.pkl"
    if not ruta_modelo.exists():
        raise FileNotFoundError(
            f"No existe el modelo final esperado en la ruta: {ruta_modelo}"
        )

    print(f"[EVALUATION] Cargando modelo desde {ruta_modelo}")
    return joblib.load(ruta_modelo)


def _validar_dataset(dataframe_training: pd.DataFrame) -> None:
    """
    Verifica la presencia del target y de las features seleccionadas.
    """
    if TARGET_COL not in dataframe_training.columns:
        raise ValueError(
            "El dataset de training no contiene la columna objetivo 'target'."
        )

    columnas_faltantes = [
        nombre_feature
        for nombre_feature in TOP_FEATURES
        if nombre_feature not in dataframe_training.columns
    ]
    if columnas_faltantes:
        raise ValueError(
            "Faltan features requeridas para evaluation: "
            f"{columnas_faltantes}"
        )


def _calcular_metricas_escaleras(
    y_val: pd.Series,
    y_pred: np.ndarray,
    numero_features: int,
) -> dict[str, float]:
    """
    Calcula métricas escalares de regresión y criterios de información.
    """
    numero_muestras = int(len(y_val))
    r2 = float(r2_score(y_val, y_pred))
    r2_ajustado = float(
        1 - (1 - r2) * (numero_muestras - 1) / (numero_muestras - numero_features - 1)
    )
    rmse = float(np.sqrt(mean_squared_error(y_val, y_pred)))
    mae = float(mean_absolute_error(y_val, y_pred))

    residuales = np.asarray(y_val) - np.asarray(y_pred)
    rss = float(np.sum(np.square(residuales)))
    rss_ajustado = max(rss, 1e-10)

    aic = float(numero_muestras * np.log(rss_ajustado / numero_muestras) + 2 * numero_features)
    bic = float(
        numero_muestras * np.log(rss_ajustado / numero_muestras)
        + numero_features * np.log(numero_muestras)
    )

    return {
        "r2": r2,
        "r2_adj": r2_ajustado,
        "rmse": rmse,
        "mae": mae,
        "aic": aic,
        "bic": bic,
    }


def _construir_residuals_vs_predicted(
    y_pred: np.ndarray,
    residuales: np.ndarray,
) -> dict:
    """
    Retorna datos para inspección de residuales vs predicción.
    """
    correlacion_heterocedasticidad = float(
        np.corrcoef(np.abs(residuales), y_pred)[0, 1]
    )
    if np.isnan(correlacion_heterocedasticidad):
        correlacion_heterocedasticidad = 0.0

    return {
        "y_pred": [float(valor) for valor in y_pred.tolist()],
        "residuals": [float(valor) for valor in residuales.tolist()],
        "heteroscedasticity_corr": correlacion_heterocedasticidad,
        "heteroscedasticity_flag": bool(abs(correlacion_heterocedasticidad) > 0.1),
    }


def _construir_qq_data(residuales: np.ndarray) -> dict:
    """
    Retorna cuantiles teóricos, cuantiles empíricos y resultado de Shapiro-Wilk.
    """
    cuantiles_teoricos, cuantiles_empiricos = probplot(residuales, dist="norm", fit=False)
    estadistico_shapiro, valor_p_shapiro = shapiro(residuales)

    return {
        "theoretical_quantiles": [float(valor) for valor in np.asarray(cuantiles_teoricos).tolist()],
        "empirical_quantiles": [float(valor) for valor in np.asarray(cuantiles_empiricos).tolist()],
        "shapiro_w": float(estadistico_shapiro),
        "shapiro_p": float(valor_p_shapiro),
        "normality_flag": bool(valor_p_shapiro > 0.05),
    }


def _construir_residuals_vs_features(
    matriz_validacion: pd.DataFrame,
    residuales: np.ndarray,
) -> dict[str, dict[str, float | bool]]:
    """
    Mide correlación entre residuales y cada feature para detectar estructura no capturada.
    """
    resultado_por_feature = {}

    for nombre_feature in TOP_FEATURES:
        correlacion_residual = float(np.corrcoef(matriz_validacion[nombre_feature], residuales)[0, 1])
        if np.isnan(correlacion_residual):
            correlacion_residual = 0.0

        resultado_por_feature[nombre_feature] = {
            "correlation": correlacion_residual,
            "unexplained_flag": bool(abs(correlacion_residual) > 0.1),
        }

    return resultado_por_feature


def _construir_learning_curves(
    modelo_cargado,
    matriz_features: pd.DataFrame,
    serie_target: pd.Series,
) -> dict:
    """
    Calcula learning curves con cv=5 y tamaños de entrenamiento crecientes.
    """
    print("[EVALUATION] Calculando learning curves.")

    train_sizes_relativos = np.linspace(0.1, 1.0, 10)
    cv_interno = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    tamanos_entrenamiento, train_scores, val_scores = learning_curve(
        estimator=modelo_cargado,
        X=matriz_features,
        y=serie_target,
        train_sizes=train_sizes_relativos,
        cv=cv_interno,
        scoring="r2",
        n_jobs=None,
    )

    return {
        "train_sizes": [int(valor) for valor in tamanos_entrenamiento.tolist()],
        "train_mean": [float(valor) for valor in np.mean(train_scores, axis=1).tolist()],
        "train_std": [float(valor) for valor in np.std(train_scores, axis=1).tolist()],
        "val_mean": [float(valor) for valor in np.mean(val_scores, axis=1).tolist()],
        "val_std": [float(valor) for valor in np.std(val_scores, axis=1).tolist()],
    }


def _clasificar_performance(gap_to_ceiling: float) -> str:
    """
    Clasifica el gap contra el techo teórico.
    """
    if gap_to_ceiling < 0.03:
        return "EXCELLENT"
    if gap_to_ceiling < 0.07:
        return "GOOD"
    return "IMPROVABLE"


def run_evaluation(train_path: str | Path) -> dict:
    """
    Evalúa el modelo final cargado desde outputs/final_model.pkl usando un split
    80/20, análisis de residuales y learning curves.
    """
    print(f"[EVALUATION] Iniciando evaluation con training={train_path}")

    try:
        dataframe_training = _cargar_training_desde_csv(train_path)
        _validar_dataset(dataframe_training)
        modelo_final = _cargar_modelo_final()

        matriz_features = dataframe_training[TOP_FEATURES].copy()
        serie_target = dataframe_training[TARGET_COL].copy()

        (
            matriz_train,
            matriz_validacion,
            y_train,
            y_val,
        ) = train_test_split(
            matriz_features,
            serie_target,
            test_size=0.2,
            random_state=RANDOM_STATE,
        )

        print("[EVALUATION] Generando predicciones sobre el split de validación 80/20.")
        y_pred = np.asarray(modelo_final.predict(matriz_validacion), dtype=float)
        residuales = np.asarray(y_val, dtype=float) - y_pred

        metricas = _calcular_metricas_escaleras(
            y_val=y_val,
            y_pred=y_pred,
            numero_features=len(TOP_FEATURES),
        )
        gap_to_ceiling = float(THEORETICAL_CEILING - metricas["r2"])
        performance_label = _clasificar_performance(gap_to_ceiling)

        resultado_evaluation = {
            "metrics": metricas,
            "theoretical_ceiling": float(THEORETICAL_CEILING),
            "gap_to_ceiling": gap_to_ceiling,
            "performance_label": performance_label,
            "residuals_vs_predicted": _construir_residuals_vs_predicted(
                y_pred=y_pred,
                residuales=residuales,
            ),
            "qq_data": _construir_qq_data(residuales=residuales),
            "residuals_vs_features": _construir_residuals_vs_features(
                matriz_validacion=matriz_validacion,
                residuales=residuales,
            ),
            "learning_curves": _construir_learning_curves(
                modelo_cargado=modelo_final,
                matriz_features=matriz_features,
                serie_target=serie_target,
            ),
        }

        print("[EVALUATION] Evaluation completado correctamente.")
        return resultado_evaluation

    except Exception as error:
        mensaje_error = f"[EVALUATION] Error durante evaluation: {error}"
        print(mensaje_error)
        raise RuntimeError(mensaje_error) from error


def _cargar_train_path_por_defecto_desde_config() -> Path:
    """
    Carga la ruta por defecto del training desde config.py solo para CLI.
    """
    ruta_config = Path(__file__).resolve().parent / "config.py"
    especificacion_modulo = spec_from_file_location("evaluation_config", ruta_config)

    if especificacion_modulo is None or especificacion_modulo.loader is None:
        raise RuntimeError(
            "No fue posible cargar config.py para la ejecución CLI de evaluation."
        )

    modulo_config = module_from_spec(especificacion_modulo)
    especificacion_modulo.loader.exec_module(modulo_config)
    return Path(modulo_config.DATA_PATH) / "training_data.csv"


if __name__ == "__main__":
    ruta_training_por_defecto = _cargar_train_path_por_defecto_desde_config()
    resultado_evaluation = run_evaluation(ruta_training_por_defecto)
    print(resultado_evaluation)
