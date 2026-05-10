from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import ks_2samp


def _cargar_datasets_desde_csv(
    train_path: str | Path,
    blind_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Carga los datasets de training y blind test desde disco.
    """
    ruta_training = Path(train_path)
    ruta_blind = Path(blind_path)

    if not ruta_training.exists():
        raise FileNotFoundError(
            f"No existe el archivo de training en la ruta: {ruta_training}"
        )

    if not ruta_blind.exists():
        raise FileNotFoundError(
            f"No existe el archivo de blind test en la ruta: {ruta_blind}"
        )

    dataframe_training = pd.read_csv(ruta_training)
    dataframe_blind = pd.read_csv(ruta_blind)
    return dataframe_training, dataframe_blind


def _obtener_columnas_feature(dataframe_training: pd.DataFrame) -> list[str]:
    """
    Detecta todas las columnas de features con prefijo feature_ y las ordena.
    """
    columnas_feature = [
        nombre_columna
        for nombre_columna in dataframe_training.columns
        if nombre_columna.startswith("feature_")
    ]

    columnas_feature.sort(key=lambda nombre_columna: int(nombre_columna.split("_")[1]))
    return columnas_feature


def _clasificar_grupo_escala(valor_maximo_training: float) -> str:
    """
    Clasifica la escala de cada feature usando el máximo del training.
    """
    if valor_maximo_training > 500:
        return "LARGE"
    if valor_maximo_training > 100:
        return "MEDIUM"
    if valor_maximo_training > 10:
        return "SMALL"
    return "TINY"


def _calcular_target_stats(serie_target: pd.Series) -> dict[str, float]:
    """
    Construye estadísticas serializables de la variable objetivo.
    """
    return {
        "mean": float(serie_target.mean()),
        "std": float(serie_target.std()),
        "min": float(serie_target.min()),
        "max": float(serie_target.max()),
        "skew": float(serie_target.skew()),
        "kurtosis": float(serie_target.kurt()),
    }


def _calcular_feature_stats(
    dataframe_training: pd.DataFrame,
    dataframe_blind: pd.DataFrame,
    columnas_feature: list[str],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """
    Calcula estadísticas por feature y arma el resumen por grupos de escala.
    """
    estadisticas_por_feature: list[dict[str, Any]] = []
    grupos_de_escala = {
        "LARGE": [],
        "MEDIUM": [],
        "SMALL": [],
        "TINY": [],
    }

    for nombre_feature in columnas_feature:
        serie_training_feature = dataframe_training[nombre_feature]
        serie_blind_feature = dataframe_blind[nombre_feature]

        valor_maximo_training = float(serie_training_feature.max())
        grupo_escala = _clasificar_grupo_escala(valor_maximo_training)
        grupos_de_escala[grupo_escala].append(nombre_feature)

        resultado_ks = ks_2samp(serie_training_feature, serie_blind_feature)

        estadisticas_por_feature.append(
            {
                "feature": nombre_feature,
                "mean": float(serie_training_feature.mean()),
                "std": float(serie_training_feature.std()),
                "min": float(serie_training_feature.min()),
                "max": float(valor_maximo_training),
                "skew": float(serie_training_feature.skew()),
                "scale_group": grupo_escala,
                "ks_stat": float(resultado_ks.statistic),
                "ks_pvalue": float(resultado_ks.pvalue),
                "distribution_shift": bool(resultado_ks.pvalue < 0.05),
            }
        )

    return estadisticas_por_feature, grupos_de_escala


def _calcular_matriz_correlacion(
    dataframe_training: pd.DataFrame,
    columnas_feature: list[str],
) -> dict[str, dict[str, float]]:
    """
    Calcula la matriz de correlación completa entre features.
    """
    matriz_correlacion = dataframe_training[columnas_feature].corr(method="pearson")
    matriz_serializable: dict[str, dict[str, float]] = {}

    for nombre_fila in columnas_feature:
        matriz_serializable[nombre_fila] = {}
        for nombre_columna in columnas_feature:
            matriz_serializable[nombre_fila][nombre_columna] = float(
                matriz_correlacion.loc[nombre_fila, nombre_columna]
            )

    return matriz_serializable


def _calcular_correlacion_con_target(
    dataframe_training: pd.DataFrame,
    columnas_feature: list[str],
    nombre_columna_target: str,
) -> tuple[dict[str, float], list[str]]:
    """
    Calcula correlación de Pearson contra el target y devuelve las features
    ordenadas por magnitud descendente.
    """
    correlaciones_con_target: list[tuple[str, float]] = []

    for nombre_feature in columnas_feature:
        correlacion_pearson = float(
            dataframe_training[nombre_feature].corr(
                dataframe_training[nombre_columna_target],
                method="pearson",
            )
        )
        correlaciones_con_target.append((nombre_feature, correlacion_pearson))

    correlaciones_con_target.sort(
        key=lambda tupla_correlacion: abs(tupla_correlacion[1]),
        reverse=True,
    )

    correlacion_target_ordenada = {
        nombre_feature: correlacion_pearson
        for nombre_feature, correlacion_pearson in correlaciones_con_target
    }

    features_sobre_umbral = [
        nombre_feature
        for nombre_feature, correlacion_pearson in correlaciones_con_target
        if abs(correlacion_pearson) > 0.1
    ]

    return correlacion_target_ordenada, features_sobre_umbral


def run_eda(train_path: str | Path, blind_path: str | Path) -> dict:
    """
    Ejecuta el análisis exploratorio básico y retorna solamente datos puros
    serializables a JSON para su consumo desde FastAPI o desde CLI.
    """
    print(f"[EDA] Iniciando análisis EDA con training={train_path} blind={blind_path}")

    try:
        dataframe_training, dataframe_blind = _cargar_datasets_desde_csv(
            train_path=train_path,
            blind_path=blind_path,
        )

        nombre_columna_target = "target"
        if nombre_columna_target not in dataframe_training.columns:
            raise ValueError(
                "El dataset de training no contiene la columna objetivo 'target'."
            )

        columnas_feature = _obtener_columnas_feature(dataframe_training)
        if not columnas_feature:
            raise ValueError(
                "No se encontraron columnas de features con prefijo 'feature_'."
            )

        columnas_faltantes_en_blind = [
            nombre_feature
            for nombre_feature in columnas_feature
            if nombre_feature not in dataframe_blind.columns
        ]
        if columnas_faltantes_en_blind:
            raise ValueError(
                "El dataset de blind test no contiene todas las features esperadas. "
                f"Faltan: {columnas_faltantes_en_blind}"
            )

        estadisticas_target = _calcular_target_stats(
            dataframe_training[nombre_columna_target]
        )
        estadisticas_por_feature, grupos_de_escala = _calcular_feature_stats(
            dataframe_training=dataframe_training,
            dataframe_blind=dataframe_blind,
            columnas_feature=columnas_feature,
        )
        matriz_correlacion = _calcular_matriz_correlacion(
            dataframe_training=dataframe_training,
            columnas_feature=columnas_feature,
        )
        correlacion_target_ordenada, features_sobre_umbral = (
            _calcular_correlacion_con_target(
                dataframe_training=dataframe_training,
                columnas_feature=columnas_feature,
                nombre_columna_target=nombre_columna_target,
            )
        )

        resultado_eda = {
            "summary": {
                "n_train": int(len(dataframe_training)),
                "n_blind": int(len(dataframe_blind)),
                "n_features": int(len(columnas_feature)),
                "missing_train": {
                    nombre_feature: int(dataframe_training[nombre_feature].isna().sum())
                    for nombre_feature in columnas_feature
                },
                "missing_blind": {
                    nombre_feature: int(dataframe_blind[nombre_feature].isna().sum())
                    for nombre_feature in columnas_feature
                },
                "target_stats": estadisticas_target,
            },
            "feature_stats": estadisticas_por_feature,
            "correlation_matrix": matriz_correlacion,
            "target_correlation": correlacion_target_ordenada,
            "pearson_above_threshold": features_sobre_umbral,
            "scale_groups": grupos_de_escala,
        }

        print("[EDA] Análisis EDA completado correctamente.")
        return resultado_eda

    except Exception as error:
        mensaje_error = (
            "[EDA] Error durante la ejecución del análisis exploratorio: "
            f"{error}"
        )
        print(mensaje_error)
        raise RuntimeError(mensaje_error) from error


def _cargar_paths_por_defecto_desde_config() -> tuple[Path, Path]:
    """
    Carga las rutas por defecto usando config.py solamente para ejecución por CLI.
    """
    ruta_config = Path(__file__).resolve().parent / "config.py"
    especificacion_modulo = spec_from_file_location("eda_config", ruta_config)
    if especificacion_modulo is None or especificacion_modulo.loader is None:
        raise RuntimeError("No fue posible cargar config.py para la ejecución CLI.")

    modulo_config = module_from_spec(especificacion_modulo)
    especificacion_modulo.loader.exec_module(modulo_config)

    ruta_training = Path(modulo_config.DATA_PATH) / "training_data.csv"
    ruta_blind = Path(modulo_config.DATA_PATH) / "blind_test_data.csv"
    return ruta_training, ruta_blind


if __name__ == "__main__":
    ruta_training_por_defecto, ruta_blind_por_defecto = (
        _cargar_paths_por_defecto_desde_config()
    )
    resultado_eda = run_eda(
        train_path=ruta_training_por_defecto,
        blind_path=ruta_blind_por_defecto,
    )
    print(resultado_eda)
