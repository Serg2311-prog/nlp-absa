"""Quantitative and qualitative error analysis helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import NEGATION_MARKERS, TABLES_DIR, TEXT_COLUMN, ensure_directories


ERROR_TYPES = [
    "false_positive",
    "false_negative",
    "neutral_confused",
    "mixed_sentiment",
    "negation",
    "implicit_aspect",
    "short_text",
    "long_text",
    "typo_suspect",
    "possible_label_noise",
    "other",
]


def _has_negation(text: str) -> bool:
    tokens = set(re.findall(r"[а-яёa-z]+", text.lower()))
    return bool(tokens & NEGATION_MARKERS) or " не " in f" {text.lower()} "


def hypothesize_error_type(
    text: str,
    task: str,
    y_true: int,
    y_pred: int,
) -> str:
    """Heuristic labels for error taxonomy (research hypotheses, not ground truth)."""
    length = len(text)
    if task == "detection":
        if y_true == 0 and y_pred == 1:
            base = "false_positive"
        elif y_true == 1 and y_pred == 0:
            base = "false_negative"
        else:
            return "other"
        if length < 40:
            return "short_text"
        if length > 1200:
            return "long_text"
        if _has_negation(text):
            return "negation"
        return base

    # sentiment
    if y_true == 1 or y_pred == 1:
        return "neutral_confused"
    if _has_negation(text):
        return "negation"
    if length < 40:
        return "short_text"
    if length > 1200:
        return "long_text"
    # rough mixed cue
    pos_cues = sum(w in text.lower() for w in ("отлич", "вкусн", "хорош", "рекоменд"))
    neg_cues = sum(w in text.lower() for w in ("плох", "ужас", "медлен", "грязн"))
    if pos_cues and neg_cues:
        return "mixed_sentiment"
    return "other"


def collect_errors(
    df: pd.DataFrame,
    *,
    aspect: str,
    task: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ids: np.ndarray,
    y_score: np.ndarray | None = None,
    max_examples: int = 30,
) -> list[dict[str, Any]]:
    """Build error example records from real predictions only."""
    id_to_row = df.set_index("review_id")
    errors: list[dict[str, Any]] = []
    for i, (yt, yp, rid) in enumerate(zip(y_true, y_pred, ids)):
        if int(yt) == int(yp):
            continue
        if rid not in id_to_row.index:
            continue
        text = str(id_to_row.loc[rid, TEXT_COLUMN])
        etype = hypothesize_error_type(text, task, int(yt), int(yp))
        rec = {
            "review_id": int(rid),
            "aspect": aspect,
            "task": task,
            "text": text[:800],
            "y_true": int(yt),
            "y_pred": int(yp),
            "score": float(y_score[i]) if y_score is not None else None,
            "error_type_hypothesis": etype,
            "explanation": (
                "Тип ошибки предложен эвристикой по тексту и паре меток; "
                "это исследовательская гипотеза, а не установленная причина."
            ),
        }
        errors.append(rec)
        if len(errors) >= max_examples:
            break
    return errors


def summarize_error_types(errors: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in errors:
        k = e.get("error_type_hypothesis", "other")
        counts[k] = counts.get(k, 0) + 1
    return counts


def save_error_report(name: str, errors: list[dict[str, Any]]) -> Path:
    ensure_directories()
    try:
        from src import runtime

        tables = Path(runtime.get("tables"))
    except Exception:
        tables = TABLES_DIR
    tables.mkdir(parents=True, exist_ok=True)
    path = tables / f"errors_{name}.json"
    payload = {
        "n_errors_shown": len(errors),
        "type_counts": summarize_error_types(errors),
        "examples": errors,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def top_linear_features(vectorizer, classifier, class_index: int = -1, k: int = 20) -> list[tuple[str, float]]:
    """Extract top features from linear model coefficients when available."""
    if not hasattr(classifier, "coef_") or vectorizer is None:
        return []
    if not hasattr(vectorizer, "get_feature_names_out"):
        return []
    names = vectorizer.get_feature_names_out()
    coef = classifier.coef_
    if coef.ndim == 1:
        weights = coef
    else:
        weights = coef[class_index]
    order = np.argsort(weights)
    top_pos = [(names[i], float(weights[i])) for i in order[-k:][::-1]]
    top_neg = [(names[i], float(weights[i])) for i in order[:k]]
    return top_pos + top_neg
