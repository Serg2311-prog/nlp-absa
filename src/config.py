"""Project paths, constants and configuration loading."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# Limit BLAS / OpenMP / MKL threads before heavy numeric imports elsewhere.
DEFAULT_BLAS_THREADS = 2


def set_thread_env(n: int = DEFAULT_BLAS_THREADS) -> None:
    """Restrict BLAS/OpenMP/MKL threads (call as early as possible)."""
    n_str = str(max(1, int(n)))
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(key, n_str)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
TABLES_DIR = ARTIFACTS_DIR / "tables"
MODELS_DIR = ARTIFACTS_DIR / "models"
LOGS_DIR = ARTIFACTS_DIR / "logs"
FEATURES_DIR = ARTIFACTS_DIR / "features"
CACHE_DIR = ARTIFACTS_DIR / "cache"

CONFIGS_DIR = PROJECT_ROOT / "configs"
REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
TESTS_DIR = PROJECT_ROOT / "tests"

DATASET_URL = (
    "https://huggingface.co/datasets/blinoff/restaurants_reviews/"
    "resolve/main/restaurants_reviews.jsonl"
)
DATASET_FILENAME = "restaurants_reviews.jsonl"
RAW_DATASET_PATH = RAW_DIR / DATASET_FILENAME

ASPECTS = ("general", "food", "interior", "service")
TEXT_COLUMN = "text"

RANDOM_STATE = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Negation / polarity cues that must not be stripped as stop-words.
PROTECTED_TOKENS = frozenset(
    {
        "не",
        "нет",
        "ни",
        "никогда",
        "без",
        "никто",
        "ничего",
        "никак",
        "нигде",
        "едва",
        "почти",
        "очень",
        "слишком",
        "совсем",
    }
)

NEGATION_MARKERS = frozenset({"не", "нет", "ни", "никогда", "без", "никто", "ничего"})


def ensure_directories() -> None:
    """Create required project directories if missing."""
    for path in (
        RAW_DIR,
        PROCESSED_DIR,
        SPLITS_DIR,
        METRICS_DIR,
        FIGURES_DIR,
        PREDICTIONS_DIR,
        TABLES_DIR,
        MODELS_DIR,
        LOGS_DIR,
        FEATURES_DIR,
        CACHE_DIR,
        REPORTS_DIR,
        NOTEBOOKS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def load_config(profile: str | Path) -> dict[str, Any]:
    """Load YAML profile from configs/ or an absolute path."""
    path = Path(profile)
    if not path.suffix:
        path = CONFIGS_DIR / f"{profile}.yaml"
    if not path.is_absolute():
        path = PROJECT_ROOT / path if path.parts[0] != "configs" else path
        if not path.exists():
            path = CONFIGS_DIR / Path(profile).name
            if not path.suffix:
                path = CONFIGS_DIR / f"{profile}.yaml"
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config: {path}")
    cfg["_config_path"] = str(path.resolve())
    return cfg


def get_random_state(cfg: dict[str, Any] | None = None) -> int:
    if cfg is None:
        return RANDOM_STATE
    return int(cfg.get("random_state", RANDOM_STATE))
