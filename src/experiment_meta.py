"""Experiment identity, integrity hashes and profile-scoped artifact paths."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.config import ARTIFACTS_DIR, PROJECT_ROOT, RAW_DATASET_PATH, ensure_directories
from src.data_loader import sha256_file

CODE_FILES = (
    "src/config.py",
    "src/data_loader.py",
    "src/validation.py",
    "src/preprocessing.py",
    "src/features.py",
    "src/baselines.py",
    "src/models.py",
    "src/training.py",
    "src/evaluation.py",
    "src/error_analysis.py",
)


def file_sha256(path: Path) -> str:
    return sha256_file(path) if path.exists() else "missing"


def code_version() -> str:
    h = hashlib.sha256()
    for rel in CODE_FILES:
        path = PROJECT_ROOT / rel
        h.update(rel.encode())
        h.update(b":")
        if path.exists():
            h.update(path.read_bytes())
        h.update(b"|")
    return h.hexdigest()[:16]


def dataset_hash(path: Path = RAW_DATASET_PATH) -> str:
    return file_sha256(path)[:16]


def config_hash(cfg: dict[str, Any]) -> str:
    """Hash scientific config only; exclude volatile resource/runtime knobs."""
    skip = {
        "min_free_ram_gb",
        "n_jobs",
        "blas_threads",
        "stages",
        "experiment_tiers",
        "_config_path",
    }
    payload = {k: v for k, v in cfg.items() if not str(k).startswith("_") and k not in skip}
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def split_hash(splits: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for name in ("train", "val", "test"):
        ids = splits.get(name)
        h.update(name.encode())
        if ids is None:
            continue
        # deterministic digest of id array
        arr = getattr(ids, "tobytes", None)
        if callable(arr):
            h.update(ids.tobytes())
        else:
            h.update(repr(list(ids)).encode())
    return h.hexdigest()[:16]


def feature_cache_key(
    *,
    profile: str,
    dataset_h: str,
    split_h: str,
    prep: str,
    feat: str,
    feat_params: dict[str, Any],
    code_h: str,
) -> str:
    raw = json.dumps(
        {
            "profile": profile,
            "dataset": dataset_h,
            "split": split_h,
            "prep": prep,
            "feat": feat,
            "params": feat_params,
            "code": code_h,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def profile_dirs(profile: str) -> dict[str, Path]:
    """Profile-scoped artifact directories (smoke results stay untouched)."""
    ensure_directories()
    root = ARTIFACTS_DIR / "runs" / profile
    dirs = {
        "root": root,
        "metrics": root / "metrics",
        "predictions": root / "predictions",
        "models": root / "models",
        "features": root / "features",
        "tables": root / "tables",
        "logs": root / "logs",
        "figures": root / "figures",
        "cache": root / "cache",
        "splits": PROJECT_ROOT / "data" / "splits" / profile,
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    # Shared linguistic lemma cache (token->lemma), versioned by code hash only
    shared_lemma = ARTIFACTS_DIR / "cache" / "lemma"
    shared_lemma.mkdir(parents=True, exist_ok=True)
    dirs["lemma_cache"] = shared_lemma
    return dirs


def integrity_payload(
    *,
    profile: str,
    stage: str,
    cfg: dict[str, Any],
    splits: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "profile": profile,
        "stage": stage,
        "dataset_hash": dataset_hash(),
        "config_hash": config_hash(cfg),
        "code_version": code_version(),
        "split_hash": split_hash(splits) if splits is not None else None,
    }
    if extra:
        payload.update(extra)
    return payload


def verify_result_integrity(result: dict[str, Any], expected: dict[str, Any]) -> tuple[bool, str]:
    """
    Resume safety: require matching profile/dataset/split.
    config_hash/code_version mismatches are warnings (resource-only config edits
    must not force re-running completed scientific experiments).
    """
    if result.get("status") != "COMPLETED":
        return False, f"status={result.get('status')}"
    for key in ("profile", "dataset_hash", "split_hash"):
        if expected.get(key) is None:
            continue
        if result.get(key) != expected.get(key):
            return False, f"mismatch:{key}:{result.get(key)}!={expected.get(key)}"
    return True, "ok"
