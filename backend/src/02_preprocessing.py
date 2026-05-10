from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


TARGET_COL = "target"
FEATURE_COLS = [f"feature_{index}" for index in range(20)]


def preprocess_data(
    training_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
) -> dict:
    """
    Aplica imputación por mediana y escalado estándar sobre train y blind test.
    """
    matriz_training = training_df[feature_cols].copy()
    serie_target = training_df[target_col].copy()
    matriz_blind = test_df[feature_cols].copy()

    imputador_mediana = SimpleImputer(strategy="median")
    escalador_estandar = StandardScaler()

    matriz_training_imputada = pd.DataFrame(
        imputador_mediana.fit_transform(matriz_training),
        columns=feature_cols,
        index=matriz_training.index,
    )
    matriz_blind_imputada = pd.DataFrame(
        imputador_mediana.transform(matriz_blind),
        columns=feature_cols,
        index=matriz_blind.index,
    )

    matriz_training_procesada = pd.DataFrame(
        escalador_estandar.fit_transform(matriz_training_imputada),
        columns=feature_cols,
        index=matriz_training.index,
    )
    matriz_blind_procesada = pd.DataFrame(
        escalador_estandar.transform(matriz_blind_imputada),
        columns=feature_cols,
        index=matriz_blind.index,
    )

    return {
        "X_train_processed": matriz_training_procesada,
        "X_test_processed": matriz_blind_procesada,
        "y_train": serie_target,
        "feature_names": feature_cols,
        "train_shape": list(matriz_training.shape),
        "test_shape": list(matriz_blind.shape),
        "processed_train_shape": list(matriz_training_procesada.shape),
        "processed_test_shape": list(matriz_blind_procesada.shape),
        "imputer_statistics": {
            nombre_feature: float(valor_estadistico)
            for nombre_feature, valor_estadistico in zip(
                feature_cols, imputador_mediana.statistics_.tolist()
            )
        },
        "scaler_mean": {
            nombre_feature: float(valor_media)
            for nombre_feature, valor_media in zip(
                feature_cols, escalador_estandar.mean_.tolist()
            )
        },
        "scaler_scale": {
            nombre_feature: float(valor_escala)
            for nombre_feature, valor_escala in zip(
                feature_cols, escalador_estandar.scale_.tolist()
            )
        },
    }


def _cargar_csv_desde_ruta(ruta_csv: str | Path) -> pd.DataFrame:
    """
    Carga un CSV y valida su existencia.
    """
    ruta_resuelta = Path(ruta_csv)
    if not ruta_resuelta.exists():
        raise FileNotFoundError(f"No existe el archivo: {ruta_resuelta}")
    return pd.read_csv(ruta_resuelta)


def run_preprocessing(train_path: str | Path, blind_path: str | Path) -> dict:
    """
    Ejecuta preprocessing desde rutas de archivos y retorna datos serializables.
    """
    print(
        f"[PREPROCESSING] Iniciando preprocessing con training={train_path} blind={blind_path}"
    )

    try:
        dataframe_training = _cargar_csv_desde_ruta(train_path)
        dataframe_blind = _cargar_csv_desde_ruta(blind_path)

        resultado_preprocessing = preprocess_data(
            training_df=dataframe_training,
            test_df=dataframe_blind,
            feature_cols=FEATURE_COLS,
            target_col=TARGET_COL,
        )

        print("[PREPROCESSING] Preprocessing completado correctamente.")
        return resultado_preprocessing

    except Exception as error:
        mensaje_error = f"[PREPROCESSING] Error durante preprocessing: {error}"
        print(mensaje_error)
        raise RuntimeError(mensaje_error) from error


def _cargar_paths_por_defecto_desde_config() -> tuple[Path, Path]:
    """
    Carga rutas por defecto desde config.py solo para ejecución CLI.
    """
    ruta_config = Path(__file__).resolve().parent / "config.py"
    especificacion_modulo = spec_from_file_location("preprocessing_config", ruta_config)

    if especificacion_modulo is None or especificacion_modulo.loader is None:
        raise RuntimeError(
            "No fue posible cargar config.py para la ejecución CLI de preprocessing."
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
    resultado_preprocessing = run_preprocessing(
        train_path=ruta_training_por_defecto,
        blind_path=ruta_blind_por_defecto,
    )
    print(resultado_preprocessing)
