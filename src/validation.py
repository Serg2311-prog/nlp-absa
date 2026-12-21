"""Schema validation, split integrity and leakage checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ASPECTS,
    RANDOM_STATE,
    SPLITS_DIR,
    TABLES_DIR,
    TEST_RATIO,
    TEXT_COLUMN,
    TRAIN_RATIO,
    VAL_RATIO,
    ensure_directories,
)


def validate_schema(df: pd.DataFrame) -> list[str]:
    """Return list of schema/label issues (empty if OK)."""
    issues: list[str] = []
    required = [TEXT_COLUMN, *ASPECTS]
    for col in required:
        if col not in df.columns:
            issues.append(f"missing_column:{col}")

    if TEXT_COLUMN in df.columns:
        empty = df[TEXT_COLUMN].isna() | (df[TEXT_COLUMN].astype(str).str.strip() == "")
        if int(empty.sum()) > 0:
            issues.append(f"empty_texts:{int(empty.sum())}")

    for aspect in ASPECTS:
        score_col = f"{aspect}_score"
        if score_col not in df.columns:
            continue
        vals = df[score_col].dropna()
        bad = vals[(vals < 0) | (vals > 10) | (~np.isclose(vals, np.round(vals)))]
        # Allow integer-like floats 0..10
        non_int = vals[~np.isclose(vals, np.round(vals))]
        out_of_range = vals[(vals < 0) | (vals > 10)]
        if len(out_of_range):
            issues.append(f"{aspect}:out_of_range:{len(out_of_range)}")
        if len(non_int):
            issues.append(f"{aspect}:non_integer_scores:{len(non_int)}")

        det = df.get(f"{aspect}_detection")
        sent = df.get(f"{aspect}_sentiment")
        if det is not None and sent is not None:
            # Sentiment defined only when detection==1
            leaked = sent.notna() & (det == 0)
            if int(leaked.sum()):
                issues.append(f"{aspect}:sentiment_on_not_mentioned:{int(leaked.sum())}")
            missing_sent = (det == 1) & sent.isna()
            if int(missing_sent.sum()):
                issues.append(
                    f"{aspect}:mentioned_without_sentiment:{int(missing_sent.sum())}"
                )

    return issues


def check_general_detection_viable(df: pd.DataFrame) -> dict[str, Any]:
    """Check whether binary detection is meaningful for aspect general."""
    det = df["general_detection"].dropna()
    n0 = int((det == 0).sum())
    n1 = int((det == 1).sum())
    viable = n0 > 0 and n1 > 0
    return {
        "aspect": "general",
        "task": "detection",
        "n_class_0": n0,
        "n_class_1": n1,
        "viable": viable,
        "note": (
            "Бинарная детекция применима."
            if viable
            else "Классы вырождены: детекция для general не применима как бинарная задача."
        ),
    }


def _multilabel_strata(df: pd.DataFrame) -> pd.Series:
    """
    Build a coarse stratification key from detection labels.

    Uses food/interior/service detection bits (+ general if both classes exist).
    Rare strata are bucketed to keep train_test_split stable.
    """
    parts = []
    for aspect in ("food", "interior", "service"):
        col = f"{aspect}_detection"
        parts.append(df[col].fillna(-1).astype(int).astype(str))
    key = parts[0]
    for p in parts[1:]:
        key = key + "_" + p
    # Bucket rare keys
    counts = key.value_counts()
    rare = counts[counts < 30].index
    key = key.where(~key.isin(rare), other="RARE")
    return key


def make_splits(
    df: pd.DataFrame,
    *,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    random_state: int = RANDOM_STATE,
    save: bool = True,
    splits_dir: Path | None = None,
    tables_dir: Path | None = None,
    profile: str | None = None,
) -> dict[str, np.ndarray]:
    """
    Split at review level. Prevent identical text_hash across splits.
    Profile-scoped directories keep smoke/standard splits isolated.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    # Deduplicate by text_hash for assignment, then map back to all ids of that hash
    # Strategy: assign each unique text_hash to one split, then expand.
    uniq = df.drop_duplicates("text_hash").copy()
    strata = _multilabel_strata(uniq)

    idx = uniq.index.to_numpy()
    y = strata.to_numpy()

    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx,
        y,
        test_size=(val_ratio + test_ratio),
        random_state=random_state,
        stratify=y,
    )
    relative_test = test_ratio / (val_ratio + test_ratio)
    idx_val, idx_test = train_test_split(
        idx_temp,
        test_size=relative_test,
        random_state=random_state,
        stratify=y_temp,
    )

    hash_to_split = {}
    for i in idx_train:
        hash_to_split[uniq.loc[i, "text_hash"]] = "train"
    for i in idx_val:
        hash_to_split[uniq.loc[i, "text_hash"]] = "val"
    for i in idx_test:
        hash_to_split[uniq.loc[i, "text_hash"]] = "test"

    split_labels = df["text_hash"].map(hash_to_split)
    if split_labels.isna().any():
        raise RuntimeError("Failed to assign split for some reviews")

    splits = {
        "train": df.loc[split_labels == "train", "review_id"].to_numpy(),
        "val": df.loc[split_labels == "val", "review_id"].to_numpy(),
        "test": df.loc[split_labels == "test", "review_id"].to_numpy(),
    }

    # Integrity: no shared text_hash across splits
    sets = {
        name: set(df.loc[df["review_id"].isin(ids), "text_hash"])
        for name, ids in splits.items()
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = sets[a] & sets[b]
        if inter:
            raise RuntimeError(f"text_hash leakage between {a} and {b}: {len(inter)}")

    if save:
        ensure_directories()
        out_splits = Path(splits_dir) if splits_dir is not None else SPLITS_DIR
        out_tables = Path(tables_dir) if tables_dir is not None else TABLES_DIR
        out_splits.mkdir(parents=True, exist_ok=True)
        out_tables.mkdir(parents=True, exist_ok=True)
        for name, ids in splits.items():
            path = out_splits / f"{name}_ids.npy"
            np.save(path, ids)
        meta = {
            "profile": profile,
            "random_state": random_state,
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "n_train": int(len(splits["train"])),
            "n_val": int(len(splits["val"])),
            "n_test": int(len(splits["test"])),
            "n_unique_train": len(sets["train"]),
            "n_unique_val": len(sets["val"]),
            "n_unique_test": len(sets["test"]),
            "n_rows": int(len(df)),
        }
        (out_splits / "split_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_tables / "split_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return splits


def load_splits(splits_dir: Path | None = None) -> dict[str, np.ndarray]:
    ensure_directories()
    root = Path(splits_dir) if splits_dir is not None else SPLITS_DIR
    return {
        name: np.load(root / f"{name}_ids.npy")
        for name in ("train", "val", "test")
    }


def assert_no_target_in_features(feature_names: list[str], aspects: tuple[str, ...] = ASPECTS) -> None:
    banned = set()
    for a in aspects:
        banned.update(
            {
                a,
                f"{a}_score",
                f"{a}_detection",
                f"{a}_sentiment",
                f"{a}_raw",
            }
        )
    banned.update({"general", "food", "interior", "service"})
    overlap = banned.intersection(set(feature_names))
    if overlap:
        raise AssertionError(f"Target leakage in feature names: {overlap}")


def subset_by_ids(df: pd.DataFrame, ids: np.ndarray) -> pd.DataFrame:
    id_set = set(map(int, ids))
    return df[df["review_id"].isin(id_set)].copy()
