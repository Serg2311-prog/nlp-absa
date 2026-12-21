"""Описательная статистика корпуса для раздела EDA (модели не обучаются).

Записывает в analysis_data/:
  eda_extended.json    — длины текстов, распределения исходных оценок, пропуски;
  label_structure.json — совместная структура оценок аспектов и General.

    python scripts/download_data.py          # если исходного файла нет
    python scripts/describe_dataset.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RAW_DATASET_PATH  # noqa: E402
from src.data_loader import load_raw_dataframe, prepare_dataframe  # noqa: E402

MAIN = ("food", "interior", "service")
ASPECTS = ("general",) + MAIN


def _quantiles(s: pd.Series) -> dict:
    q = s.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {"mean": float(s.mean()), "min": int(s.min()), "max": int(s.max()),
            **{f"q{int(k * 100):02d}": float(v) for k, v in q.items()}}


def eda_extended(df: pd.DataFrame) -> dict:
    chars = df["text"].str.len()
    words = df["text"].str.split().str.len()
    edges = list(range(0, 5001, 100))
    hist, _ = np.histogram(chars.clip(upper=5000), bins=edges)
    out = {
        "n": int(len(df)),
        "n_duplicate_texts": int(df["text_hash"].duplicated().sum()),
        "length_chars": _quantiles(chars),
        "length_words": _quantiles(words),
        "length_hist_chars": {"bin_edges": edges, "counts": hist.tolist(),
                              "note": "значения больше 5000 символов отнесены к последнему интервалу"},
        "raw_score_distribution": {},
        "missing_annotation": {},
        "median_chars_by_sentiment": {},
    }
    for a in ASPECTS:
        s = df[f"{a}_score"]
        out["raw_score_distribution"][a] = {str(int(k)): int(v) for k, v in s.value_counts().sort_index().items()}
        out["missing_annotation"][a] = int(s.isna().sum())
        sent = df[f"{a}_sentiment"]
        out["median_chars_by_sentiment"][a] = {
            str(int(k)): float(chars[sent.eq(k)].median()) for k in sorted(sent.dropna().unique())
        }
    return out


def label_structure(df: pd.DataFrame) -> dict:
    zero = {a: df[f"{a}_score"].eq(0) for a in ASPECTS}
    all_main_zero = zero["food"] & zero["interior"] & zero["service"]
    any_main_zero = zero["food"] | zero["interior"] | zero["service"]
    agreement = {}
    for i, a in enumerate(MAIN):
        for b in MAIN[i + 1:]:
            m = df[f"{a}_detection"].notna() & df[f"{b}_detection"].notna()
            agreement[f"{a}_vs_{b}"] = {
                "n_both_labeled": int(m.sum()),
                "share_equal": float((df.loc[m, f"{a}_detection"] == df.loc[m, f"{b}_detection"]).mean()),
            }
    general_pos = df["general_score"].gt(0)
    chars = df["text"].str.len()
    return {
        "n": int(len(df)),
        "n_zero_by_aspect": {a: int(zero[a].sum()) for a in ASPECTS},
        "n_all_three_main_zero": int(all_main_zero.sum()),
        "n_some_but_not_all_main_zero": int((any_main_zero & ~all_main_zero).sum()),
        "detection_label_agreement": agreement,
        "general_gt0_total": int(general_pos.sum()),
        "general_gt0_when_main_zero": int((general_pos & all_main_zero).sum()),
        "general_gt0_when_main_rated": int((general_pos & ~all_main_zero).sum()),
        "general_score_when_main_zero": {
            str(int(k)): int(v) for k, v in df.loc[all_main_zero, "general_score"].value_counts().sort_index().items()
        },
        "median_chars_main_zero": float(chars[all_main_zero].median()),
        "median_chars_main_rated": float(chars[~all_main_zero].median()),
        "interpretation": (
            "Нулевая оценка Food, Interior и Service ставится одновременно всем трём аспектам, "
            "а ненулевая оценка General встречается только в этих отзывах. Поэтому бинарная "
            "«детекция» по этим меткам отражает наличие в отзыве блока аспектных оценок, "
            "а не упоминание конкретного аспекта в тексте."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "analysis_data")
    args = parser.parse_args()
    if not RAW_DATASET_PATH.exists():
        print(f"Нет исходного файла {RAW_DATASET_PATH.relative_to(ROOT)}; запустите scripts/download_data.py")
        return 1
    df = prepare_dataframe(load_raw_dataframe())
    args.out.mkdir(parents=True, exist_ok=True)
    for name, payload in (("eda_extended", eda_extended(df)), ("label_structure", label_structure(df))):
        (args.out / f"{name}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{name}.json записан")
    return 0


if __name__ == "__main__":
    sys.exit(main())
