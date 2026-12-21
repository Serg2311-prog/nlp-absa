"""Dataset download, loading and label transformation."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    ASPECTS,
    DATASET_FILENAME,
    DATASET_URL,
    RAW_DATASET_PATH,
    RAW_DIR,
    TABLES_DIR,
    TEXT_COLUMN,
    ensure_directories,
)


MISSING_MARKERS = {"-", "", "nan", "none", "null", "na"}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_dataset(
    url: str = DATASET_URL,
    dest: Path = RAW_DATASET_PATH,
    force: bool = False,
) -> dict[str, Any]:
    """Download raw JSONL if missing. Never overwrite unless force=True."""
    ensure_directories()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        meta = _passport_from_file(dest, downloaded=False)
        _write_passport(meta)
        return meta

    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)  # noqa: S310 — fixed public URL
    tmp.replace(dest)
    meta = _passport_from_file(dest, downloaded=True, url=url)
    _write_passport(meta)
    return meta


def _passport_from_file(
    path: Path,
    *,
    downloaded: bool,
    url: str = DATASET_URL,
) -> dict[str, Any]:
    return {
        "source_url": url,
        "local_path": str(path.resolve()),
        "filename": path.name,
        "download_utc": datetime.now(timezone.utc).isoformat() if downloaded else None,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "license_note": (
            "Источник: Hugging Face dataset blinoff/restaurants_reviews. "
            "Перед публикацией результатов проверьте карточку датасета и условия использования."
        ),
    }


def _write_passport(meta: dict[str, Any]) -> Path:
    ensure_directories()
    path = TABLES_DIR / "dataset_passport.json"
    # Merge with existing non-null download_utc if re-check only.
    if path.exists() and meta.get("download_utc") is None:
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("download_utc"):
                meta["download_utc"] = old["download_utc"]
            if old.get("sha256") == meta.get("sha256"):
                meta["n_records"] = old.get("n_records", meta.get("n_records"))
        except Exception:
            pass
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_raw_dataframe(path: Path = RAW_DATASET_PATH) -> pd.DataFrame:
    """Load raw JSONL; keep original columns; do not mutate source file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run scripts/download_data.py first."
        )
    df = pd.read_json(path, lines=True)
    return df


def normalize_aspect_raw(value: Any) -> float | np.floating | None:
    """
    Normalize a single aspect cell to float score or None (missing).

    '-' and empty markers → None (missing annotation).
    Numeric strings and numbers kept as float.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (int, np.integer)):
        return float(value)
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return None
        return float(value)
    s = str(value).strip()
    if s.lower() in MISSING_MARKERS:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def score_to_detection(score: float | None) -> int | None:
    """0 → not mentioned; 1–10 → mentioned; None → missing."""
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return None
    if score == 0:
        return 0
    if 1 <= score <= 10:
        return 1
    return None


def score_to_sentiment(score: float | None) -> int | None:
    """
    Sentiment only for mentioned aspects.
    1–4 → 0 (neg), 5 → 1 (neu), 6–10 → 2 (pos).
    0 or missing → None (not a sentiment sample).
    """
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return None
    if score == 0:
        return None
    if 1 <= score <= 4:
        return 0
    if score == 5:
        return 1
    if 6 <= score <= 10:
        return 2
    return None


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build working frame with normalized aspect scores and ML targets.

    Original raw scores preserved as `{aspect}_raw`.
    Missing annotations stay as NaN (never coerced to 0).
    """
    out = df.copy()
    if TEXT_COLUMN not in out.columns:
        raise KeyError(f"Missing required column: {TEXT_COLUMN}")

    out[TEXT_COLUMN] = out[TEXT_COLUMN].astype(str)
    # Preserve source id if present; internal sequential id is used for splits.
    if "review_id" in out.columns:
        out["source_review_id"] = out["review_id"]
    out["review_id"] = np.arange(len(out), dtype=np.int64)
    out["text_hash"] = (
        out[TEXT_COLUMN]
        .str.strip()
        .str.lower()
        .map(lambda x: hashlib.sha1(x.encode("utf-8")).hexdigest())
    )

    for aspect in ASPECTS:
        if aspect not in out.columns:
            raise KeyError(f"Missing aspect column: {aspect}")
        raw_norm = out[aspect].map(normalize_aspect_raw)
        out[f"{aspect}_score"] = pd.to_numeric(raw_norm, errors="coerce")
        out[f"{aspect}_detection"] = out[f"{aspect}_score"].map(score_to_detection)
        out[f"{aspect}_sentiment"] = out[f"{aspect}_score"].map(score_to_sentiment)

    return out


def sample_subset(
    df: pd.DataFrame,
    max_rows: int | None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Deterministic subset for smoke tests."""
    if max_rows is None or max_rows >= len(df):
        return df.reset_index(drop=True)
    return (
        df.sample(n=max_rows, random_state=random_state)
        .sort_values("review_id")
        .reset_index(drop=True)
    )


def update_passport_stats(df: pd.DataFrame, passport_path: Path | None = None) -> dict[str, Any]:
    """Attach volume / missingness stats to dataset passport."""
    ensure_directories()
    path = passport_path or (TABLES_DIR / "dataset_passport.json")
    meta: dict[str, Any] = {}
    if path.exists():
        meta = json.loads(path.read_text(encoding="utf-8"))

    import hashlib

    raw_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "restaurants_reviews.jsonl"
    with raw_path.open("rb") as f:
        actual_sha = hashlib.file_digest(f, "sha256").hexdigest()

    previous_sha = meta.get("sha256")
    if previous_sha and previous_sha.lower() != actual_sha:
        raise ValueError("Dataset checksum mismatch")

    meta["sha256"] = actual_sha
    meta["n_records"] = int(len(df))
    meta["n_unique_texts"] = int(df[TEXT_COLUMN].astype(str).str.strip().nunique())
    meta["columns"] = list(df.columns)
    missing: dict[str, Any] = {}
    for aspect in ASPECTS:
        if aspect in df.columns:
            # map(None) becomes NaN inside a Series — use isna(), not `is None`.
            scores = pd.to_numeric(df[aspect].map(normalize_aspect_raw), errors="coerce")
            missing[aspect] = {
                "n_missing_annotation": int(scores.isna().sum()),
                "n_zero_not_mentioned": int((scores == 0).sum()),
                "n_mentioned_1_10": int(((scores >= 1) & (scores <= 10)).sum()),
            }
    meta["missingness"] = missing
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def get_label_series(
    df: pd.DataFrame,
    aspect: str,
    task: str,
) -> pd.Series:
    """Return target series for aspect/task; NaN where undefined."""
    if task == "detection":
        col = f"{aspect}_detection"
    elif task == "sentiment":
        col = f"{aspect}_sentiment"
    else:
        raise ValueError(f"Unknown task: {task}")
    if col not in df.columns:
        raise KeyError(col)
    return df[col]
