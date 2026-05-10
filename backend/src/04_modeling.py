from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


optuna.logging.set_verbosity(optuna.logging.WARNING)


RANDOM_STATE = 42
TARGET_COL = "target"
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
    Devuelve la ruta de outputs, priorizando el volumen compartido de Docker.
    """
    ruta_outputs_docker = Path("/outputs")
    if ruta_outputs_docker.exists():
        return ruta_outputs_docker
    return _obtener_project_root() / "outputs"


def _cargar_training_desde_csv(train_path: str | Path) -> pd.DataFrame:
    """
    Carga el dataset de training desde disco y valida su existencia.
    """
    ruta_training = Path(train_path)
    if not ruta_training.exists():
        raise FileNotFoundError(
            f"No existe el archivo de training en la ruta indicada: {ruta_training}"
        )

    dataframe_training = pd.read_csv(ruta_training)
    return dataframe_training


def _validar_columnas_requeridas(dataframe_training: pd.DataFrame) -> None:
    """
    Verifica que estén presentes el target y las features seleccionadas.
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
            "Faltan features seleccionadas requeridas para modeling: "
            f"{columnas_faltantes}"
        )


def _crear_modelos_candidatos() -> dict[str, Any]:
    """
    Construye los cinco modelos candidatos solicitados.
    Los modelos lineales se encapsulan en un pipeline con escalado.
    """
    return {
        "ElasticNet": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", ElasticNet(random_state=RANDOM_STATE, max_iter=10000)),
            ]
        ),
        "Ridge": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", Ridge()),
            ]
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),
        "RandomForestRegressor": RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_estimators=300,
            n_jobs=-1,
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),
    }


def _evaluar_modelos_baseline(
    matriz_features: pd.DataFrame,
    serie_target: pd.Series,
) -> dict[str, dict[str, float | list[float]]]:
    """
    Evalúa los cinco candidatos con outer CV y retorna todos los fold scores.
    """
    print("[MODELING] Evaluando modelos baseline con outer CV.")

    outer_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    modelos_candidatos = _crear_modelos_candidatos()
    resultados_baseline = {}

    for nombre_modelo, modelo_candidato in modelos_candidatos.items():
        print(f"[MODELING] Ejecutando outer CV para {nombre_modelo}.")
        scores_cv = cross_val_score(
            estimator=modelo_candidato,
            X=matriz_features,
            y=serie_target,
            scoring="r2",
            cv=outer_cv,
            n_jobs=None,
        )

        resultados_baseline[nombre_modelo] = {
            "cv_scores": [float(valor_score) for valor_score in scores_cv.tolist()],
            "mean": float(np.mean(scores_cv)),
            "std": float(np.std(scores_cv)),
        }

    return resultados_baseline


def _crear_modelo_para_optuna(nombre_modelo: str, trial: optuna.Trial):
    """
    Crea un modelo parametrizado para la búsqueda bayesiana.
    """
    if nombre_modelo == "GradientBoostingRegressor":
        return GradientBoostingRegressor(
            random_state=RANDOM_STATE,
            n_estimators=trial.suggest_int("n_estimators", 100, 1000),
            max_depth=trial.suggest_int("max_depth", 2, 6),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
        )

    if nombre_modelo == "HistGradientBoostingRegressor":
        return HistGradientBoostingRegressor(
            random_state=RANDOM_STATE,
            max_iter=trial.suggest_int("max_iter", 100, 1000),
            max_depth=trial.suggest_int("max_depth", 2, 8),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            l2_regularization=trial.suggest_float("l2_regularization", 0.0, 10.0),
        )

    raise ValueError(
        "La optimización bayesiana solo está definida para "
        "GradientBoostingRegressor e HistGradientBoostingRegressor."
    )


def _optimizar_modelo_con_optuna(
    nombre_modelo: str,
    matriz_features: pd.DataFrame,
    serie_target: pd.Series,
) -> tuple[dict[str, Any], float, list[tuple[int, float]]]:
    """
    Ejecuta la optimización bayesiana con Optuna sobre el modelo indicado.
    El objetivo minimiza el negativo de R².
    """
    print(f"[MODELING] Iniciando optimización bayesiana para {nombre_modelo}.")

    inner_cv = KFold(n_splits=5, shuffle=True, random_state=0)

    def funcion_objetivo(trial: optuna.Trial) -> float:
        modelo_trial = _crear_modelo_para_optuna(nombre_modelo, trial)
        scores_cv = cross_val_score(
            estimator=modelo_trial,
            X=matriz_features,
            y=serie_target,
            scoring="r2",
            cv=inner_cv,
            n_jobs=None,
        )
        media_r2 = float(np.mean(scores_cv))
        return -media_r2

    estudio_optuna = optuna.create_study(direction="minimize")
    estudio_optuna.optimize(funcion_objetivo, n_trials=50)

    curva_convergencia: list[tuple[int, float]] = []
    mejor_valor_hasta_ahora = np.inf

    for indice_trial, trial in enumerate(estudio_optuna.trials, start=1):
        if trial.value is None:
            continue
        if trial.value < mejor_valor_hasta_ahora:
            mejor_valor_hasta_ahora = trial.value
        curva_convergencia.append((indice_trial, float(-mejor_valor_hasta_ahora)))

    return (
        estudio_optuna.best_params,
        float(-estudio_optuna.best_value),
        curva_convergencia,
    )


def _evaluar_modelo_tuneado_con_outer_cv(
    nombre_modelo: str,
    parametros_optimos: dict[str, Any],
    matriz_features: pd.DataFrame,
    serie_target: pd.Series,
) -> tuple[list[float], float, float]:
    """
    Evalúa el modelo ya tuneado usando el outer CV final.
    """
    print(f"[MODELING] Evaluando outer CV del modelo tuneado {nombre_modelo}.")

    outer_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    modelo_base = _crear_modelo_para_optuna(
        nombre_modelo,
        _TrialFalsoParaParametros(parametros_optimos),
    )

    scores_cv = cross_val_score(
        estimator=modelo_base,
        X=matriz_features,
        y=serie_target,
        scoring="r2",
        cv=outer_cv,
        n_jobs=None,
    )

    return (
        [float(valor_score) for valor_score in scores_cv.tolist()],
        float(np.mean(scores_cv)),
        float(np.std(scores_cv)),
    )


class _TrialFalsoParaParametros:
    """
    Adaptador mínimo para recrear modelos desde un diccionario de parámetros.
    """

    def __init__(self, parametros_fijos: dict[str, Any]):
        self.parametros_fijos = parametros_fijos

    def suggest_int(self, nombre_parametro: str, minimo: int, maximo: int) -> int:
        return int(self.parametros_fijos[nombre_parametro])

    def suggest_float(
        self,
        nombre_parametro: str,
        minimo: float,
        maximo: float,
        log: bool = False,
    ) -> float:
        return float(self.parametros_fijos[nombre_parametro])


def _calcular_wilcoxon_pvalues(
    baseline_scores: dict[str, dict[str, float | list[float]]]
) -> dict[str, float]:
    """
    Compara los fold scores de cada par de modelos usando Wilcoxon.
    """
    print("[MODELING] Calculando comparación estadística de Wilcoxon.")

    nombres_modelos = list(baseline_scores.keys())
    pvalues_por_par = {}

    for indice_modelo_a, nombre_modelo_a in enumerate(nombres_modelos):
        for nombre_modelo_b in nombres_modelos[indice_modelo_a + 1 :]:
            scores_modelo_a = baseline_scores[nombre_modelo_a]["cv_scores"]
            scores_modelo_b = baseline_scores[nombre_modelo_b]["cv_scores"]

            try:
                estadistico_wilcoxon = wilcoxon(scores_modelo_a, scores_modelo_b)
                valor_p = float(estadistico_wilcoxon.pvalue)
            except ValueError:
                valor_p = 1.0

            clave_comparacion = f"{nombre_modelo_a} vs {nombre_modelo_b}"
            pvalues_por_par[clave_comparacion] = valor_p

    return pvalues_por_par


def _extraer_importancia_del_modelo(
    modelo_entrenado,
    columnas_feature: list[str],
) -> dict[str, float]:
    """
    Obtiene importancia de features de forma genérica para árboles o modelos lineales.
    """
    estimador_final = modelo_entrenado
    if hasattr(modelo_entrenado, "named_steps") and "model" in modelo_entrenado.named_steps:
        estimador_final = modelo_entrenado.named_steps["model"]

    if hasattr(estimador_final, "feature_importances_"):
        importancias_crudas = np.asarray(
            estimador_final.feature_importances_,
            dtype=float,
        )
    elif hasattr(estimador_final, "coef_"):
        importancias_crudas = np.abs(np.asarray(estimador_final.coef_, dtype=float))
    else:
        return {nombre_feature: 0.0 for nombre_feature in columnas_feature}

    suma_importancias = float(np.sum(importancias_crudas))
    if np.isclose(suma_importancias, 0.0):
        return {nombre_feature: 0.0 for nombre_feature in columnas_feature}

    importancias_normalizadas = importancias_crudas / suma_importancias
    return {
        nombre_feature: float(valor_importancia)
        for nombre_feature, valor_importancia in zip(
            columnas_feature, importancias_normalizadas.tolist()
        )
    }


def _entrenar_y_guardar_modelo_final(
    nombre_modelo_ganador: str,
    parametros_ganadores: dict[str, Any],
    matriz_features: pd.DataFrame,
    serie_target: pd.Series,
) -> tuple[Any, Path]:
    """
    Entrena el modelo ganador con todos los datos y lo guarda en outputs/.
    """
    print(f"[MODELING] Entrenando modelo final ganador: {nombre_modelo_ganador}.")

    modelo_final = _crear_modelo_para_optuna(
        nombre_modelo_ganador,
        _TrialFalsoParaParametros(parametros_ganadores),
    )
    modelo_final.fit(matriz_features, serie_target)

    ruta_outputs = _obtener_outputs_path()
    ruta_outputs.mkdir(parents=True, exist_ok=True)
    ruta_modelo_final = ruta_outputs / "final_model.pkl"
    joblib.dump(modelo_final, ruta_modelo_final)

    print(f"[MODELING] Modelo final guardado en {ruta_modelo_final}.")
    return modelo_final, ruta_modelo_final


def run_modeling(train_path: str | Path) -> dict:
    """
    Ejecuta la comparación de modelos, la optimización bayesiana y el entrenamiento
    final usando exclusivamente las features seleccionadas del paso anterior.
    """
    print(f"[MODELING] Iniciando modeling con training={train_path}")

    try:
        dataframe_training = _cargar_training_desde_csv(train_path)
        _validar_columnas_requeridas(dataframe_training)

        matriz_features = dataframe_training[TOP_FEATURES].copy()
        serie_target = dataframe_training[TARGET_COL].copy()

        baseline_scores = _evaluar_modelos_baseline(
            matriz_features=matriz_features,
            serie_target=serie_target,
        )

        nombres_modelos_ordenados = sorted(
            baseline_scores.keys(),
            key=lambda nombre_modelo: baseline_scores[nombre_modelo]["mean"],
            reverse=True,
        )
        mejores_dos_modelos = nombres_modelos_ordenados[:2]

        print(
            "[MODELING] Mejores modelos baseline para optimización: "
            f"{mejores_dos_modelos}"
        )

        bayesian_opt = {}
        evaluaciones_tuneadas = {}

        for nombre_modelo in mejores_dos_modelos:
            if nombre_modelo not in {
                "GradientBoostingRegressor",
                "HistGradientBoostingRegressor",
            }:
                print(
                    "[MODELING] El modelo en top 2 no es optimizable por la grilla "
                    f"pedida: {nombre_modelo}. Se omitirá."
                )
                continue

            (
                mejores_parametros,
                mejor_score_cv,
                curva_convergencia,
            ) = _optimizar_modelo_con_optuna(
                nombre_modelo=nombre_modelo,
                matriz_features=matriz_features,
                serie_target=serie_target,
            )

            bayesian_opt[nombre_modelo] = {
                "best_params": mejores_parametros,
                "best_cv_score": float(mejor_score_cv),
                "convergence": curva_convergencia,
            }

            (
                scores_tuneados_outer,
                media_tuneada_outer,
                std_tuneado_outer,
            ) = _evaluar_modelo_tuneado_con_outer_cv(
                nombre_modelo=nombre_modelo,
                parametros_optimos=mejores_parametros,
                matriz_features=matriz_features,
                serie_target=serie_target,
            )

            evaluaciones_tuneadas[nombre_modelo] = {
                "cv_scores": scores_tuneados_outer,
                "mean": media_tuneada_outer,
                "std": std_tuneado_outer,
                "params": mejores_parametros,
            }

        if not evaluaciones_tuneadas:
            raise RuntimeError(
                "No fue posible optimizar ninguno de los modelos candidatos esperados."
            )

        nombre_modelo_ganador = max(
            evaluaciones_tuneadas.keys(),
            key=lambda nombre_modelo: evaluaciones_tuneadas[nombre_modelo]["mean"],
        )
        informacion_ganadora = evaluaciones_tuneadas[nombre_modelo_ganador]

        modelo_final_entrenado, ruta_modelo_final = _entrenar_y_guardar_modelo_final(
            nombre_modelo_ganador=nombre_modelo_ganador,
            parametros_ganadores=informacion_ganadora["params"],
            matriz_features=matriz_features,
            serie_target=serie_target,
        )

        importancias_feature = _extraer_importancia_del_modelo(
            modelo_entrenado=modelo_final_entrenado,
            columnas_feature=TOP_FEATURES,
        )

        wilcoxon_pvalues = _calcular_wilcoxon_pvalues(baseline_scores)

        resultado_modeling = {
            "baseline_scores": baseline_scores,
            "bayesian_opt": bayesian_opt,
            "wilcoxon_pvalues": wilcoxon_pvalues,
            "winner": {
                "model_name": nombre_modelo_ganador,
                "params": informacion_ganadora["params"],
                "cv_r2_mean": float(informacion_ganadora["mean"]),
                "cv_r2_std": float(informacion_ganadora["std"]),
            },
            "feature_importance": importancias_feature,
            "all_features_used": TOP_FEATURES.copy(),
        }

        print("[MODELING] Modeling completado correctamente.")
        return resultado_modeling

    except Exception as error:
        mensaje_error = f"[MODELING] Error durante modeling: {error}"
        print(mensaje_error)
        raise RuntimeError(mensaje_error) from error


def _cargar_train_path_por_defecto_desde_config() -> Path:
    """
    Carga la ruta por defecto del training desde config.py solo para CLI.
    """
    ruta_config = Path(__file__).resolve().parent / "config.py"
    especificacion_modulo = spec_from_file_location("modeling_config", ruta_config)

    if especificacion_modulo is None or especificacion_modulo.loader is None:
        raise RuntimeError(
            "No fue posible cargar config.py para la ejecución CLI de modeling."
        )

    modulo_config = module_from_spec(especificacion_modulo)
    especificacion_modulo.loader.exec_module(modulo_config)
    return Path(modulo_config.DATA_PATH) / "training_data.csv"


if __name__ == "__main__":
    ruta_training_por_defecto = _cargar_train_path_por_defecto_desde_config()
    resultado_modeling = run_modeling(ruta_training_por_defecto)
    print(resultado_modeling)
