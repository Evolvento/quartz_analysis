from pathlib import Path
import os
import sys


FROZEN = bool(getattr(sys, "frozen", False))
DESKTOP_MODE = os.environ.get("APP_DESKTOP", "0").strip().lower() in {"1", "true", "yes", "on"}
RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2])).resolve()
APP_DIR = RESOURCE_DIR if FROZEN else Path(__file__).resolve().parents[2]
BACKEND_DIR = RESOURCE_DIR / "backend" if FROZEN else Path(__file__).resolve().parents[1]
PROJECT_DIR = APP_DIR.parent
ROOT_DIR = APP_DIR


def _path_setting(name: str, default: Path) -> Path:
    raw_value = os.environ.get(name)
    if not raw_value:
        return default.resolve()
    configured = Path(raw_value).expanduser()
    if not configured.is_absolute():
        configured = APP_DIR / configured
    return configured.resolve()


def _default_storage_dir() -> Path:
    if DESKTOP_MODE:
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "GrainAnalysis"
        return Path.home() / "AppData" / "Local" / "GrainAnalysis"
    return APP_DIR / "storage"


MODELS_DIR = _path_setting("MODELS_DIR", BACKEND_DIR / "models")
ECPN_MODELS_DIR = _path_setting("ECPN_MODELS_DIR", MODELS_DIR / "ecpn")
ECPN_DIR = _path_setting("ECPN_DIR", ECPN_MODELS_DIR)
GSAT_DIR = _path_setting("GSAT_DIR", PROJECT_DIR / "grain-size-analysis-tools")
FRONTEND_DIR = _path_setting("FRONTEND_DIR", RESOURCE_DIR / "frontend_dist" if FROZEN else APP_DIR / "frontend" / "dist")
STORAGE_DIR = _path_setting("STORAGE_DIR", _default_storage_dir())
OUTPUT_DIR = STORAGE_DIR / "outputs"
MODEL_REGISTRY_DIR = STORAGE_DIR / "models"
TRAINING_DIR = STORAGE_DIR / "training"
DB_PATH = STORAGE_DIR / "grain_analysis.sqlite3"

_default_database_url = f"sqlite:///{DB_PATH.as_posix()}" if DESKTOP_MODE else "postgresql+psycopg://grain:grain@localhost:5432/grain_analysis"
DATABASE_URL = os.environ.get("DATABASE_URL", _default_database_url)
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
CELERY_BROKER_URL = os.environ.get("CELERY_BROKER_URL", REDIS_URL)
CELERY_RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", REDIS_URL)
FRONTEND_ORIGINS = os.environ.get(
    "FRONTEND_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
).split(",")

SAMPLES_DIR = _path_setting("SAMPLES_DIR", BACKEND_DIR / "samples")
SAMPLE_IMAGE = _path_setting("SAMPLE_IMAGE_PATH", SAMPLES_DIR / "38_01_h1w1_1im.jpg")
SAMPLE_MASK = _path_setting("SAMPLE_MASK_PATH", SAMPLES_DIR / "fused_38_01_h1w1label.png")

ECPN_DEVICE = os.environ.get("ECPN_DEVICE", "cpu").strip() or "cpu"
ECPN_RUNTIME = os.environ.get("ECPN_RUNTIME", "auto").strip().lower()
if ECPN_RUNTIME not in {"auto", "onnx", "torch"}:
    raise ValueError("ECPN_RUNTIME must be one of: auto, onnx, torch")
ECPN_ONNX_SINGLE = _path_setting("ECPN_ONNX_SINGLE", ECPN_MODELS_DIR / "MLEEP-single.onnx")
ECPN_ONNX_MULTI = _path_setting("ECPN_ONNX_MULTI", ECPN_MODELS_DIR / "MLEEP-multi.onnx")

RUNTIME_DIRS = (OUTPUT_DIR, MODEL_REGISTRY_DIR, TRAINING_DIR)


def ensure_runtime_dirs() -> None:
    for directory in RUNTIME_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


ensure_runtime_dirs()
