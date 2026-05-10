from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
TARGET_COL = "target"
TOP_FEATURES = ["feature_2", "feature_13", "feature_9", "feature_11", "feature_18"]
CONFORMAL_COVERAGE_LEVEL = 0.90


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


def _cargar_csv(ruta_archivo: str | Path) -> pd.DataFrame:
    """
    Carga un CSV y valida que exista.
    """
    ruta_resuelta = Path(ruta_archivo)
    if not ruta_resuelta.exists():
        raise FileNotFoundError(f"No existe el archivo: {ruta_resuelta}")
    return pd.read_csv(ruta_resuelta)


def _cargar_modelo_final() -> object:
    """
    Carga el modelo final guardado en outputs/final_model.pkl.
    """
    ruta_modelo = _obtener_outputs_path() / "final_model.pkl"
    if not ruta_modelo.exists():
        raise FileNotFoundError(
            f"No existe el modelo final esperado en la ruta: {ruta_modelo}"
        )

    print(f"[PREDICTION] Cargando modelo desde {ruta_modelo}")
    return joblib.load(ruta_modelo)


def _validar_datasets(
    dataframe_training: pd.DataFrame,
    dataframe_blind: pd.DataFrame,
) -> None:
    """
    Verifica columnas requeridas en training y blind.
    """
    if TARGET_COL not in dataframe_training.columns:
        raise ValueError(
            "El dataset de training no contiene la columna objetivo 'target'."
        )

    columnas_faltantes_training = [
        nombre_feature
        for nombre_feature in TOP_FEATURES
        if nombre_feature not in dataframe_training.columns
    ]
    if columnas_faltantes_training:
        raise ValueError(
            "Faltan features requeridas en training: "
            f"{columnas_faltantes_training}"
        )

    columnas_faltantes_blind = [
        nombre_feature
        for nombre_feature in TOP_FEATURES
        if nombre_feature not in dataframe_blind.columns
    ]
    if columnas_faltantes_blind:
        raise ValueError(
            "Faltan features requeridas en blind test: "
            f"{columnas_faltantes_blind}"
        )


def _calcular_shift_por_feature(
    dataframe_training: pd.DataFrame,
    dataframe_blind: pd.DataFrame,
) -> dict[str, dict[str, float | bool]]:
    """
    Ejecuta KS test por feature entre train y blind para detectar shift.
    """
    print("[PREDICTION] Analizando distribution shift por feature.")

    resultado_shift = {}
    for nombre_feature in TOP_FEATURES:
        resultado_ks = ks_2samp(
            dataframe_training[nombre_feature],
            dataframe_blind[nombre_feature],
        )
        resultado_shift[nombre_feature] = {
            "ks_stat": float(resultado_ks.statistic),
            "ks_pvalue": float(resultado_ks.pvalue),
            "shift_detected": bool(resultado_ks.pvalue < 0.05),
        }

    return resultado_shift


def _calcular_comparacion_distribuciones(
    y_pred: np.ndarray,
    y_train: pd.Series,
) -> tuple[dict[str, float | bool], int]:
    """
    Compara la distribución de predicciones con la del target de training
    y mide cuántas predicciones quedan fuera de un rango plausible.
    """
    print("[PREDICTION] Comparando distribución de predicciones vs training target.")

    resultado_ks = ks_2samp(y_pred, y_train)
    media_train = float(y_train.mean())
    std_train = float(y_train.std())
    minimo_train = float(y_train.min())
    maximo_train = float(y_train.max())

    limite_inferior_plausible = minimo_train - 2 * std_train
    limite_superior_plausible = maximo_train + 2 * std_train

    fuera_de_rango = (
        (y_pred < limite_inferior_plausible) | (y_pred > limite_superior_plausible)
    )
    cantidad_fuera_de_rango = int(np.sum(fuera_de_rango))

    return (
        {
            "pred_mean": float(np.mean(y_pred)),
            "pred_std": float(np.std(y_pred)),
            "train_mean": media_train,
            "train_std": std_train,
            "ks_stat": float(resultado_ks.statistic),
            "ks_pvalue": float(resultado_ks.pvalue),
            "distributions_similar": bool(resultado_ks.pvalue > 0.05),
        },
        cantidad_fuera_de_rango,
    )


def _calcular_cuantil_conformal(
    modelo_cargado,
    dataframe_training: pd.DataFrame,
) -> float:
    """
    Usa residuales del split 80/20 como conjunto de calibración para intervalos conformales.
    """
    print("[PREDICTION] Calculando calibración conformal con residuales de validación.")

    matriz_features = dataframe_training[TOP_FEATURES].copy()
    serie_target = dataframe_training[TARGET_COL].copy()

    _, matriz_validacion, _, y_validacion = train_test_split(
        matriz_features,
        serie_target,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    predicciones_validacion = np.asarray(
        modelo_cargado.predict(matriz_validacion),
        dtype=float,
    )
    residuales_absolutos = np.abs(np.asarray(y_validacion, dtype=float) - predicciones_validacion)
    cuantile_conformal = float(np.quantile(residuales_absolutos, CONFORMAL_COVERAGE_LEVEL))
    return cuantile_conformal


def _construir_intervalos_conformales(
    y_pred: np.ndarray,
    cuantile_conformal: float,
) -> dict:
    """
    Construye intervalos conformales alrededor de cada predicción.
    """
    limites_inferiores = y_pred - cuantile_conformal
    limites_superiores = y_pred + cuantile_conformal

    return {
        "lower": [float(valor) for valor in limites_inferiores.tolist()],
        "upper": [float(valor) for valor in limites_superiores.tolist()],
        "width_mean": float(np.mean(limites_superiores - limites_inferiores)),
        "coverage_level": float(CONFORMAL_COVERAGE_LEVEL),
    }


def _guardar_predicciones_csv(y_pred: np.ndarray) -> Path:
    """
    Guarda las predicciones en outputs/predictions.csv con la columna target_pred.
    """
    ruta_outputs = _obtener_outputs_path()
    ruta_outputs.mkdir(parents=True, exist_ok=True)
    ruta_csv = ruta_outputs / "predictions.csv"

    dataframe_predicciones = pd.DataFrame({"target_pred": y_pred})
    dataframe_predicciones.to_csv(ruta_csv, index=False)

    print(f"[PREDICTION] Predicciones guardadas en {ruta_csv}")
    return ruta_csv


def run_prediction(train_path: str | Path, blind_path: str | Path) -> dict:
    """
    Carga el modelo final, predice sobre blind test, analiza shift, compara la
    distribución de predicciones y construye intervalos conformales al 90%.
    """
    print(
        f"[PREDICTION] Iniciando prediction con training={train_path} blind={blind_path}"
    )

    try:
        dataframe_training = _cargar_csv(train_path)
        dataframe_blind = _cargar_csv(blind_path)
        _validar_datasets(dataframe_training, dataframe_blind)
        modelo_final = _cargar_modelo_final()

        analisis_shift = _calcular_shift_por_feature(
            dataframe_training=dataframe_training,
            dataframe_blind=dataframe_blind,
        )

        print("[PREDICTION] Generando predicciones sobre blind test.")
        matriz_blind = dataframe_blind[TOP_FEATURES].copy()
        y_pred = np.asarray(modelo_final.predict(matriz_blind), dtype=float)

        comparacion_distribuciones, cantidad_fuera_de_rango = (
            _calcular_comparacion_distribuciones(
                y_pred=y_pred,
                y_train=dataframe_training[TARGET_COL],
            )
        )

        cuantile_conformal = _calcular_cuantil_conformal(
            modelo_cargado=modelo_final,
            dataframe_training=dataframe_training,
        )
        intervalos_prediccion = _construir_intervalos_conformales(
            y_pred=y_pred,
            cuantile_conformal=cuantile_conformal,
        )

        ruta_csv = _guardar_predicciones_csv(y_pred)

        resultado_prediction = {
            "n_predictions": int(len(y_pred)),
            "predictions": [float(valor) for valor in y_pred.tolist()],
            "prediction_intervals": intervalos_prediccion,
            "distribution_comparison": comparacion_distribuciones,
            "shift_analysis": analisis_shift,
            "out_of_range_count": cantidad_fuera_de_rango,
            "csv_path": str(ruta_csv),
        }

        print("[PREDICTION] Prediction completado correctamente.")
        return resultado_prediction

    except Exception as error:
        mensaje_error = f"[PREDICTION] Error durante prediction: {error}"
        print(mensaje_error)
        raise RuntimeError(mensaje_error) from error


def _cargar_paths_por_defecto_desde_config() -> tuple[Path, Path]:
    """
    Carga rutas por defecto desde config.py solo para ejecución CLI.
    """
    ruta_config = Path(__file__).resolve().parent / "config.py"
    especificacion_modulo = spec_from_file_location("prediction_config", ruta_config)

    if especificacion_modulo is None or especificacion_modulo.loader is None:
        raise RuntimeError(
            "No fue posible cargar config.py para la ejecución CLI de prediction."
        )

    modulo_config = module_from_spec(especificacion_modulo)
    especificacion_modulo.loader.exec_module(modulo_config)

    ruta_training = Path(modulo_config.DATA_PATH) / "training_data.csv"
    ruta_blind = Path(modulo_config.DATA_PATH) / "blind_test_data.csv"
    return ruta_training, ruta_blind


if __name__ == "__main__":
    ruta_training_por_defecto, ruta_blind_por_defecto = (
        _cargar_paths_por_defecto_desde_config()
    )
    resultado_prediction = run_prediction(
        train_path=ruta_training_por_defecto,
        blind_path=ruta_blind_por_defecto,
    )
    print(resultado_prediction)
