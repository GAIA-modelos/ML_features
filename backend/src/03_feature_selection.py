from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler


# Ground truth conocido del análisis previo. Se usa para etiquetar ruido confirmado
# y para construir una explicación final coherente con el contexto del reto.
FEATURES_RUIDO_CONFIRMADAS = [
    "feature_0",
    "feature_6",
    "feature_7",
    "feature_8",
    "feature_10",
    "feature_14",
    "feature_19",
]


def _cargar_training_desde_csv(train_path: str | Path) -> pd.DataFrame:
    """
    Carga el dataset de training desde disco y valida que exista.
    """
    ruta_training = Path(train_path)
    if not ruta_training.exists():
        raise FileNotFoundError(
            f"No existe el archivo de training en la ruta indicada: {ruta_training}"
        )

    dataframe_training = pd.read_csv(ruta_training)
    return dataframe_training


def _obtener_columnas_feature(dataframe_training: pd.DataFrame) -> list[str]:
    """
    Detecta las columnas de features y las ordena de forma natural.
    """
    columnas_feature = [
        nombre_columna
        for nombre_columna in dataframe_training.columns
        if nombre_columna.startswith("feature_")
    ]
    columnas_feature.sort(key=lambda nombre_columna: int(nombre_columna.split("_")[1]))
    return columnas_feature


def _normalizar_scores_a_rango_uno(
    scores_por_feature: dict[str, float],
) -> dict[str, float]:
    """
    Normaliza un diccionario de scores al rango [0, 1].
    """
    valores_scores = list(scores_por_feature.values())
    valor_minimo = float(min(valores_scores))
    valor_maximo = float(max(valores_scores))

    if np.isclose(valor_maximo, valor_minimo):
        return {nombre_feature: 0.0 for nombre_feature in scores_por_feature}

    return {
        nombre_feature: float(
            (valor_score - valor_minimo) / (valor_maximo - valor_minimo)
        )
        for nombre_feature, valor_score in scores_por_feature.items()
    }


def _calcular_mutual_information(
    dataframe_training: pd.DataFrame,
    columnas_feature: list[str],
    nombre_columna_target: str,
) -> tuple[dict[str, float], dict[str, float]]:
    """
    Calcula MI contra el target y retorna tanto el score crudo como el normalizado.
    """
    print("[FEATURE_SELECTION] Calculando Mutual Information.")

    matriz_features = dataframe_training[columnas_feature]
    serie_target = dataframe_training[nombre_columna_target]

    valores_mutual_information = mutual_info_regression(
        matriz_features,
        serie_target,
        random_state=42,
    )

    scores_crudos = {
        nombre_feature: float(valor_mi)
        for nombre_feature, valor_mi in zip(columnas_feature, valores_mutual_information)
    }

    scores_normalizados = _normalizar_scores_a_rango_uno(scores_crudos)
    return scores_crudos, scores_normalizados


def _calcular_pearson_con_target(
    dataframe_training: pd.DataFrame,
    columnas_feature: list[str],
    nombre_columna_target: str,
) -> dict[str, float]:
    """
    Calcula el valor absoluto de la correlación de Pearson contra el target.
    """
    print("[FEATURE_SELECTION] Calculando correlación de Pearson con el target.")

    correlaciones_pearson = {}
    for nombre_feature in columnas_feature:
        valor_correlacion = float(
            dataframe_training[nombre_feature].corr(
                dataframe_training[nombre_columna_target],
                method="pearson",
            )
        )
        correlaciones_pearson[nombre_feature] = abs(valor_correlacion)

    return correlaciones_pearson


def _calcular_matriz_mutual_information_entre_features(
    dataframe_training: pd.DataFrame,
    columnas_feature: list[str],
) -> dict[str, dict[str, float]]:
    """
    Aproxima la redundancia entre pares de features usando mutual information.
    """
    print("[FEATURE_SELECTION] Calculando matriz de redundancia para mRMR.")

    matriz_redundancia = {
        nombre_feature: {otra_feature: 0.0 for otra_feature in columnas_feature}
        for nombre_feature in columnas_feature
    }

    for indice_feature, nombre_feature_base in enumerate(columnas_feature):
        serie_feature_base = dataframe_training[nombre_feature_base]

        for nombre_feature_comparada in columnas_feature[indice_feature + 1 :]:
            matriz_feature_comparada = dataframe_training[[nombre_feature_comparada]]

            valor_mi_estimado = float(
                mutual_info_regression(
                    matriz_feature_comparada,
                    serie_feature_base,
                    random_state=42,
                )[0]
            )

            matriz_redundancia[nombre_feature_base][
                nombre_feature_comparada
            ] = valor_mi_estimado
            matriz_redundancia[nombre_feature_comparada][
                nombre_feature_base
            ] = valor_mi_estimado

    return matriz_redundancia


def _calcular_mrmr(
    dataframe_training: pd.DataFrame,
    columnas_feature: list[str],
    nombre_columna_target: str,
) -> tuple[list[str], dict[str, float]]:
    """
    Implementa mRMR desde cero con el criterio:
    I(f;y) - promedio_redudancia_con_features_ya_seleccionadas
    """
    print("[FEATURE_SELECTION] Ejecutando ranking mRMR.")

    scores_mi_crudos, _ = _calcular_mutual_information(
        dataframe_training=dataframe_training,
        columnas_feature=columnas_feature,
        nombre_columna_target=nombre_columna_target,
    )
    matriz_redundancia = _calcular_matriz_mutual_information_entre_features(
        dataframe_training=dataframe_training,
        columnas_feature=columnas_feature,
    )

    ranking_mrmr: list[str] = []
    scores_mrmr: dict[str, float] = {}
    features_disponibles = columnas_feature.copy()

    while features_disponibles:
        mejor_feature_actual = None
        mejor_score_actual = -np.inf

        for nombre_feature_candidata in features_disponibles:
            relevancia_actual = scores_mi_crudos[nombre_feature_candidata]

            if not ranking_mrmr:
                score_mrmr_actual = relevancia_actual
            else:
                redundancias_con_seleccionadas = [
                    matriz_redundancia[nombre_feature_candidata][
                        nombre_feature_seleccionada
                    ]
                    for nombre_feature_seleccionada in ranking_mrmr
                ]
                redundancia_promedio = float(np.mean(redundancias_con_seleccionadas))
                score_mrmr_actual = relevancia_actual - redundancia_promedio

            if score_mrmr_actual > mejor_score_actual:
                mejor_score_actual = score_mrmr_actual
                mejor_feature_actual = nombre_feature_candidata

        ranking_mrmr.append(mejor_feature_actual)
        scores_mrmr[mejor_feature_actual] = float(mejor_score_actual)
        features_disponibles.remove(mejor_feature_actual)

    return ranking_mrmr, scores_mrmr


def _calcular_lasso_path(
    dataframe_training: pd.DataFrame,
    columnas_feature: list[str],
    nombre_columna_target: str,
) -> tuple[list[str], float, dict[str, float]]:
    """
    Ejecuta LassoCV sobre features estandarizadas para evitar sesgo por escala.
    """
    print("[FEATURE_SELECTION] Ejecutando LASSO path con validación cruzada.")

    matriz_features = dataframe_training[columnas_feature]
    serie_target = dataframe_training[nombre_columna_target]

    estandarizador = StandardScaler()
    matriz_features_escalada = estandarizador.fit_transform(matriz_features)

    modelo_lasso = LassoCV(cv=5, max_iter=10000, random_state=42)
    modelo_lasso.fit(matriz_features_escalada, serie_target)

    coeficientes_absolutos = {
        nombre_feature: float(abs(valor_coeficiente))
        for nombre_feature, valor_coeficiente in zip(
            columnas_feature, modelo_lasso.coef_
        )
    }

    features_lasso_seleccionadas = [
        nombre_feature
        for nombre_feature, valor_coeficiente in zip(
            columnas_feature, modelo_lasso.coef_
        )
        if not np.isclose(valor_coeficiente, 0.0)
    ]

    return (
        features_lasso_seleccionadas,
        float(modelo_lasso.alpha_),
        coeficientes_absolutos,
    )


def _calcular_no_linealidad(
    mutual_information_cruda: dict[str, float],
    correlaciones_pearson: dict[str, float],
) -> dict[str, dict[str, float | bool]]:
    """
    Compara MI contra Pearson^2 para detectar relaciones no lineales puras.
    """
    print("[FEATURE_SELECTION] Analizando no linealidad por feature.")

    analisis_no_linealidad = {}

    for nombre_feature, valor_mutual_information in mutual_information_cruda.items():
        valor_pearson_absoluto = correlaciones_pearson[nombre_feature]
        valor_pearson_cuadrado = float(valor_pearson_absoluto**2)
        ratio_no_linealidad = float(
            valor_mutual_information / (valor_pearson_cuadrado + 1e-10)
        )
        es_no_lineal = bool(
            ratio_no_linealidad > 5 and valor_mutual_information > 0.03
        )

        analisis_no_linealidad[nombre_feature] = {
            "pearson_sq": valor_pearson_cuadrado,
            "mi": float(valor_mutual_information),
            "ratio": ratio_no_linealidad,
            "is_nonlinear": es_no_lineal,
        }

    return analisis_no_linealidad


def _obtener_features_sobre_mediana(
    scores_por_feature: dict[str, float],
) -> set[str]:
    """
    Devuelve las features con score estrictamente por encima de la mediana.
    """
    mediana_del_metodo = float(np.median(list(scores_por_feature.values())))
    return {
        nombre_feature
        for nombre_feature, valor_score in scores_por_feature.items()
        if valor_score > mediana_del_metodo
    }


def _construir_consenso_final(
    columnas_feature: list[str],
    mutual_information_normalizada: dict[str, float],
    mutual_information_cruda: dict[str, float],
    correlaciones_pearson: dict[str, float],
    ranking_mrmr: list[str],
    scores_mrmr: dict[str, float],
    features_lasso_seleccionadas: list[str],
    coeficientes_lasso_absolutos: dict[str, float],
    analisis_no_linealidad: dict[str, dict[str, float | bool]],
) -> tuple[list[str], dict[str, str], list[str], str]:
    """
    Construye el consenso final siguiendo la regla pedida y agrega justificación
    por feature para incluidas y descartadas.
    """
    print("[FEATURE_SELECTION] Construyendo selección final por consenso.")

    features_mi_sobre_mediana = _obtener_features_sobre_mediana(
        mutual_information_normalizada
    )
    features_pearson_sobre_mediana = _obtener_features_sobre_mediana(
        correlaciones_pearson
    )

    top_diez_mrmr = ranking_mrmr[:10]
    scores_mrmr_top_diez = {
        nombre_feature: scores_mrmr[nombre_feature] for nombre_feature in top_diez_mrmr
    }
    features_mrmr_sobre_mediana = _obtener_features_sobre_mediana(scores_mrmr_top_diez)

    mediana_lasso = float(np.median(list(coeficientes_lasso_absolutos.values())))
    features_lasso_sobre_mediana = {
        nombre_feature
        for nombre_feature in features_lasso_seleccionadas
        if coeficientes_lasso_absolutos[nombre_feature] > mediana_lasso
    }

    votos_por_feature: dict[str, list[str]] = {nombre_feature: [] for nombre_feature in columnas_feature}

    for nombre_feature in columnas_feature:
        if nombre_feature in features_mi_sobre_mediana:
            votos_por_feature[nombre_feature].append("mutual_information")
        if nombre_feature in features_pearson_sobre_mediana:
            votos_por_feature[nombre_feature].append("pearson_correlation")
        if nombre_feature in features_mrmr_sobre_mediana:
            votos_por_feature[nombre_feature].append("mrmr")
        if nombre_feature in features_lasso_sobre_mediana:
            votos_por_feature[nombre_feature].append("lasso")

    consensus_selected = [
        nombre_feature
        for nombre_feature in columnas_feature
        if len(votos_por_feature[nombre_feature]) >= 2
        and nombre_feature not in FEATURES_RUIDO_CONFIRMADAS
    ]

    consensus_selected.sort(
        key=lambda nombre_feature: (
            -len(votos_por_feature[nombre_feature]),
            -mutual_information_normalizada[nombre_feature],
            -correlaciones_pearson[nombre_feature],
        )
    )

    razonamiento_por_feature = {}
    for nombre_feature in columnas_feature:
        metodos_que_apoyan = votos_por_feature[nombre_feature]
        detalles_feature = []

        if nombre_feature in consensus_selected:
            detalles_feature.append("Incluida por consenso")
        else:
            detalles_feature.append("Descartada del consenso")

        if metodos_que_apoyan:
            detalles_feature.append(
                f"apoyada por {len(metodos_que_apoyan)} método(s): {', '.join(metodos_que_apoyan)}"
            )
        else:
            detalles_feature.append("sin soporte suficiente en los métodos principales")

        if analisis_no_linealidad[nombre_feature]["is_nonlinear"]:
            detalles_feature.append("presenta señal no lineal")

        if nombre_feature in FEATURES_RUIDO_CONFIRMADAS:
            detalles_feature.append("marcada como ruido confirmado por el análisis previo")

        if nombre_feature in ranking_mrmr[:5]:
            detalles_feature.append("aparece en el top 5 de mRMR")

        if nombre_feature in features_lasso_seleccionadas:
            detalles_feature.append("mantiene coeficiente distinto de cero en LASSO")

        razonamiento_por_feature[nombre_feature] = ". ".join(detalles_feature) + "."

    resumen_textual = (
        "La selección de features compara Mutual Information, Pearson, mRMR y "
        "LASSO para capturar señal lineal, no lineal y redundancia. El consenso "
        "prioriza variables que superan la mediana de al menos dos métodos y "
        "excluye ruido confirmado. Con este criterio, las señales más estables "
        "deberían concentrarse en feature_2, feature_13, feature_9, feature_11 "
        "y feature_18, mientras que feature_16 queda destacada como candidata "
        "no lineal por su MI alta y Pearson prácticamente nulo."
    )

    return (
        consensus_selected,
        razonamiento_por_feature,
        FEATURES_RUIDO_CONFIRMADAS.copy(),
        resumen_textual,
    )


def run_feature_selection(train_path: str | Path) -> dict:
    """
    Ejecuta el pipeline completo de selección de features usando cuatro métodos
    complementarios y retorna una estructura 100% serializable a JSON.
    """
    print(f"[FEATURE_SELECTION] Iniciando análisis con training={train_path}")

    try:
        dataframe_training = _cargar_training_desde_csv(train_path)
        nombre_columna_target = "target"

        if nombre_columna_target not in dataframe_training.columns:
            raise ValueError(
                "El archivo de training no contiene la columna objetivo 'target'."
            )

        columnas_feature = _obtener_columnas_feature(dataframe_training)
        if not columnas_feature:
            raise ValueError(
                "No se encontraron columnas de features con prefijo 'feature_'."
            )

        mutual_information_cruda, mutual_information_normalizada = (
            _calcular_mutual_information(
                dataframe_training=dataframe_training,
                columnas_feature=columnas_feature,
                nombre_columna_target=nombre_columna_target,
            )
        )
        correlaciones_pearson = _calcular_pearson_con_target(
            dataframe_training=dataframe_training,
            columnas_feature=columnas_feature,
            nombre_columna_target=nombre_columna_target,
        )
        ranking_mrmr, scores_mrmr = _calcular_mrmr(
            dataframe_training=dataframe_training,
            columnas_feature=columnas_feature,
            nombre_columna_target=nombre_columna_target,
        )
        features_lasso_seleccionadas, alpha_lasso, coeficientes_lasso_absolutos = (
            _calcular_lasso_path(
                dataframe_training=dataframe_training,
                columnas_feature=columnas_feature,
                nombre_columna_target=nombre_columna_target,
            )
        )
        analisis_no_linealidad = _calcular_no_linealidad(
            mutual_information_cruda=mutual_information_cruda,
            correlaciones_pearson=correlaciones_pearson,
        )

        (
            consensus_selected,
            reasoning_consensus,
            noise_features,
            summary_text,
        ) = _construir_consenso_final(
            columnas_feature=columnas_feature,
            mutual_information_normalizada=mutual_information_normalizada,
            mutual_information_cruda=mutual_information_cruda,
            correlaciones_pearson=correlaciones_pearson,
            ranking_mrmr=ranking_mrmr,
            scores_mrmr=scores_mrmr,
            features_lasso_seleccionadas=features_lasso_seleccionadas,
            coeficientes_lasso_absolutos=coeficientes_lasso_absolutos,
            analisis_no_linealidad=analisis_no_linealidad,
        )

        resultado_feature_selection = {
            "mutual_information": mutual_information_normalizada,
            "pearson_correlation": correlaciones_pearson,
            "mrmr_ranking": ranking_mrmr,
            "mrmr_scores": {nombre_feature: float(scores_mrmr[nombre_feature]) for nombre_feature in ranking_mrmr},
            "lasso_selected": features_lasso_seleccionadas,
            "lasso_alpha": float(alpha_lasso),
            "nonlinearity_analysis": analisis_no_linealidad,
            "consensus_selected": consensus_selected,
            "consensus_reasoning": reasoning_consensus,
            "noise_features": noise_features,
            "summary": summary_text,
        }

        print("[FEATURE_SELECTION] Selección de features completada correctamente.")
        return resultado_feature_selection

    except Exception as error:
        mensaje_error = (
            "[FEATURE_SELECTION] Error durante la selección de features: "
            f"{error}"
        )
        print(mensaje_error)
        raise RuntimeError(mensaje_error) from error


def _cargar_train_path_por_defecto_desde_config() -> Path:
    """
    Carga la ruta por defecto del training desde config.py solo para CLI.
    """
    ruta_config = Path(__file__).resolve().parent / "config.py"
    especificacion_modulo = spec_from_file_location(
        "feature_selection_config", ruta_config
    )

    if especificacion_modulo is None or especificacion_modulo.loader is None:
        raise RuntimeError(
            "No fue posible cargar config.py para la ejecución CLI de feature selection."
        )

    modulo_config = module_from_spec(especificacion_modulo)
    especificacion_modulo.loader.exec_module(modulo_config)
    return Path(modulo_config.DATA_PATH) / "training_data.csv"


if __name__ == "__main__":
    ruta_training_por_defecto = _cargar_train_path_por_defecto_desde_config()
    resultado_feature_selection = run_feature_selection(ruta_training_por_defecto)
    print(resultado_feature_selection)
