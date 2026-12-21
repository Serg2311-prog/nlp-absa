"""Mutable runtime context for profile-scoped paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import (
    CACHE_DIR,
    FEATURES_DIR,
    FIGURES_DIR,
    LOGS_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    SPLITS_DIR,
    TABLES_DIR,
)
from src.experiment_meta import profile_dirs

_CTX: dict[str, Any] = {
    "profile": "default",
    "metrics": METRICS_DIR,
    "predictions": PREDICTIONS_DIR,
    "models": MODELS_DIR,
    "features": FEATURES_DIR,
    "tables": TABLES_DIR,
    "logs": LOGS_DIR,
    "figures": FIGURES_DIR,
    "cache": CACHE_DIR,
    "splits": SPLITS_DIR,
    "lemma_cache": CACHE_DIR,
    "integrity": {},
}


def activate_profile(profile: str) -> dict[str, Path]:
    dirs = profile_dirs(profile)
    _CTX["profile"] = profile
    for k, v in dirs.items():
        if k == "root":
            continue
        _CTX[k] = v
    return dirs


def get(key: str) -> Any:
    return _CTX[key]


def profile() -> str:
    return str(_CTX["profile"])


def set_integrity(payload: dict[str, Any]) -> None:
    _CTX["integrity"] = dict(payload)


def integrity() -> dict[str, Any]:
    return dict(_CTX.get("integrity") or {})
