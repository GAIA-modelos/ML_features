from pathlib import Path


CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = (
    CURRENT_FILE.parents[2]
    if CURRENT_FILE.parents[1].name == "backend"
    else CURRENT_FILE.parents[1]
)

DATA_PATH = PROJECT_ROOT / "data"
OUTPUTS_PATH = Path("/outputs") if Path("/outputs").exists() else PROJECT_ROOT / "outputs"
RANDOM_STATE = 42
TARGET_COL = "target"
FEATURE_COLS = [f"feature_{index}" for index in range(20)]
TOP_FEATURES = ["feature_2", "feature_13", "feature_9", "feature_11", "feature_18"]
