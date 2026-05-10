import asyncio
import json
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
TRAIN_PATH = "data/training_data.csv"
BLIND_PATH = "data/blind_test_data.csv"
AVAILABLE_MODULES = [
    "eda",
    "preprocessing",
    "feature-selection",
    "modeling",
    "evaluation",
    "prediction",
]


def _load_module(filename: str, alias: str):
    spec = spec_from_file_location(alias, SRC_DIR / filename)
    module = module_from_spec(spec)
    if spec is None or spec.loader is None:
        raise ImportError(f"No fue posible cargar el módulo {filename}")
    spec.loader.exec_module(module)
    return module


config = _load_module("config.py", "config")

app = FastAPI(title="ML Modeling Challenge API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _make_json_serializable(value):
    if isinstance(value, dict):
        return {str(key): _make_json_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_make_json_serializable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _result_file_path(module_name: str) -> Path:
    normalized_name = module_name.replace("-", "_")
    return config.OUTPUTS_PATH / f"{normalized_name}_result.json"


def _save_result(module_name: str, result: dict) -> Path:
    config.OUTPUTS_PATH.mkdir(parents=True, exist_ok=True)
    file_path = _result_file_path(module_name)
    serializable_result = _make_json_serializable(result)
    with file_path.open("w", encoding="utf-8") as result_file:
        json.dump(serializable_result, result_file, ensure_ascii=False, indent=2)
    return file_path


def _load_result(module_name: str) -> dict:
    file_path = _result_file_path(module_name)
    if not file_path.exists():
        raise FileNotFoundError(
            f"No existe un resultado guardado para el módulo '{module_name}'."
        )
    with file_path.open("r", encoding="utf-8") as result_file:
        return json.load(result_file)


def _train_and_blind_paths() -> tuple[Path, Path]:
    return Path(TRAIN_PATH), Path(BLIND_PATH)


async def _execute_module(module_name: str) -> dict:
    train_path, blind_path = _train_and_blind_paths()

    if module_name == "eda":
        eda_module = _load_module("01_eda.py", "eda_runtime")
        result = eda_module.run_eda(train_path=train_path, blind_path=blind_path)
    elif module_name == "preprocessing":
        preprocessing_module = _load_module("02_preprocessing.py", "preprocessing_runtime")
        result = preprocessing_module.run_preprocessing(
            train_path=train_path,
            blind_path=blind_path,
        )
    elif module_name == "feature-selection":
        feature_module = _load_module("03_feature_selection.py", "feature_runtime")
        result = feature_module.run_feature_selection(train_path=train_path)
    elif module_name == "modeling":
        modeling_module = _load_module("04_modeling.py", "modeling_runtime")
        result = await asyncio.wait_for(
            asyncio.to_thread(modeling_module.run_modeling, train_path),
            timeout=300,
        )
    elif module_name == "evaluation":
        evaluation_module = _load_module("05_evaluation.py", "evaluation_runtime")
        result = evaluation_module.run_evaluation(train_path=train_path)
    elif module_name == "prediction":
        prediction_module = _load_module("06_prediction.py", "prediction_runtime")
        result = prediction_module.run_prediction(
            train_path=train_path,
            blind_path=blind_path,
        )
    else:
        raise ValueError(f"Módulo no soportado: {module_name}")

    _save_result(module_name, result)
    return _make_json_serializable(result)


@app.middleware("http")
async def log_request_timing(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    elapsed_seconds = time.perf_counter() - start_time
    print(
        f"[API] {request.method} {request.url.path} completed in "
        f"{elapsed_seconds:.3f}s with status {response.status_code}"
    )
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    elapsed_message = f"[API] Error en {request.method} {request.url.path}: {exc}"
    print(elapsed_message)
    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)},
    )


@app.on_event("startup")
def ensure_outputs_dir():
    config.OUTPUTS_PATH.mkdir(parents=True, exist_ok=True)


@app.get("/health")
def health():
    return {"status": "ok", "modules": AVAILABLE_MODULES}


@app.post("/run/eda")
async def run_eda_endpoint():
    start_time = time.perf_counter()
    try:
        result = await _execute_module("eda")
        print(f"[API] /run/eda execution time: {time.perf_counter() - start_time:.3f}s")
        return result
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"EDA falló: {error}") from error


@app.post("/run/preprocessing")
async def run_preprocessing_endpoint():
    start_time = time.perf_counter()
    try:
        result = await _execute_module("preprocessing")
        print(
            f"[API] /run/preprocessing execution time: "
            f"{time.perf_counter() - start_time:.3f}s"
        )
        return result
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Preprocessing falló: {error}",
        ) from error


@app.post("/run/feature-selection")
async def run_feature_selection_endpoint():
    start_time = time.perf_counter()
    try:
        result = await _execute_module("feature-selection")
        print(
            f"[API] /run/feature-selection execution time: "
            f"{time.perf_counter() - start_time:.3f}s"
        )
        return result
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Feature selection falló: {error}",
        ) from error


@app.post("/run/modeling")
async def run_modeling_endpoint():
    start_time = time.perf_counter()
    try:
        result = await _execute_module("modeling")
        print(
            f"[API] /run/modeling execution time: "
            f"{time.perf_counter() - start_time:.3f}s"
        )
        return result
    except asyncio.TimeoutError as error:
        raise HTTPException(
            status_code=500,
            detail="Modeling excedió el timeout de 300 segundos.",
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Modeling falló: {error}",
        ) from error


@app.post("/run/evaluation")
async def run_evaluation_endpoint():
    start_time = time.perf_counter()
    try:
        result = await _execute_module("evaluation")
        print(
            f"[API] /run/evaluation execution time: "
            f"{time.perf_counter() - start_time:.3f}s"
        )
        return result
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Evaluation falló: {error}",
        ) from error


@app.post("/run/prediction")
async def run_prediction_endpoint():
    start_time = time.perf_counter()
    try:
        result = await _execute_module("prediction")
        print(
            f"[API] /run/prediction execution time: "
            f"{time.perf_counter() - start_time:.3f}s"
        )
        return result
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction falló: {error}",
        ) from error


@app.get("/results/{module}")
def get_saved_result(module: str):
    if module not in AVAILABLE_MODULES:
        raise HTTPException(status_code=404, detail=f"Módulo no soportado: {module}")

    try:
        return _load_result(module)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"No fue posible cargar el resultado de {module}: {error}",
        ) from error
