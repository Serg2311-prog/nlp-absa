"""Сборка сводных таблиц расширенной серии из сохранённых result.json.

Источник: artifacts/runs/extended/*/result.json (восемь представлений)
и artifacts/runs/extended_optimized/*/result.json (char_3_6, char_wb_3_6).
Записи char_3_6/char_wb_3_6 из каталога extended являются незавершённой
попыткой и не входят в опубликованные результаты.

Скрипт не обучает модели. Режим --check сравнивает собранные таблицы
с файлами в analysis_data/ и ничего не записывает.

    python scripts/build_analysis_tables.py --check
    python scripts/build_analysis_tables.py --runs-dir artifacts/runs --out analysis_data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

REGISTRY_COLUMNS = [
    "stage", "feature", "task", "aspect", "classifier", "class_weight", "C",
    "split", "fraction", "seed", "solver", "status", "primary_score",
    "n_train", "n_eval", "fit_seconds", "predict_seconds", "converged",
]
KEY = ["stage", "feature", "task", "aspect", "classifier", "class_weight",
       "C", "fraction", "seed", "solver"]
OPTIMIZED_FEATURES = ("char_3_6", "char_wb_3_6")


def collect(runs_dir: Path) -> pd.DataFrame:
    rows = []
    sources = [("extended", lambda f: f not in OPTIMIZED_FEATURES),
               ("extended_optimized", lambda f: f in OPTIMIZED_FEATURES)]
    for name, keep in sources:
        folder = runs_dir / name
        if not folder.is_dir():
            raise FileNotFoundError(f"Не найден каталог результатов: {folder}")
        for path in sorted(folder.glob("*/result.json")):
            r = json.loads(path.read_text(encoding="utf-8"))
            if keep(r["feature"]):
                rows.append({c: r[c] for c in REGISTRY_COLUMNS})
    return pd.DataFrame(rows, columns=REGISTRY_COLUMNS)


def select_final(registry: pd.DataFrame) -> pd.DataFrame:
    """Финальные строки с валидационной оценкой выбранной конфигурации."""
    final = registry[registry.stage.eq("final")].copy()
    val = registry[registry.stage.isin(["search", "general_binary"])].copy()
    key = ["feature", "task", "aspect", "classifier", "class_weight", "C", "solver"]
    for df in (final, val):
        df["_cw"] = df["class_weight"].fillna("none")
    val = val[val.fraction.eq(1.0) & val.seed.eq(42)]
    merged = final.merge(
        val[[k if k != "class_weight" else "_cw" for k in key] + ["primary_score"]],
        on=[k if k != "class_weight" else "_cw" for k in key],
        how="left", suffixes=("", "_val"),
    )
    if merged.primary_score_val.isna().any():
        raise ValueError("Для части финальных конфигураций нет валидационной оценки")
    out = merged.rename(columns={"primary_score_val": "val_score", "primary_score": "test_score"})
    return out[["stage", "feature", "task", "aspect", "classifier", "class_weight", "C",
                "split", "fraction", "seed", "solver", "val_score", "test_score", "fit_seconds"]]


def test_comparison(final: pd.DataFrame) -> pd.DataFrame:
    """Плоская таблица: строка — представление, столбец — задача/аспект."""
    q = final.assign(column=final.task + "_" + final.aspect)
    return q.pivot(index="feature", columns="column", values="test_score").sort_index(axis=1).reset_index()


def feature_costs(runs_dir: Path) -> list[dict]:
    """Время построения представлений из сохранённых журналов запусков."""
    out = []
    for name, folder in [("word_tfidf", "extended"), ("char_tfidf", "extended"),
                         ("hybrid_tfidf", "extended"), ("w2v", "extended"), ("fasttext", "extended"),
                         ("char_3_6", "extended_optimized"), ("char_wb_3_6", "extended_optimized")]:
        d = json.loads((runs_dir / folder / f"{name}_features.json").read_text(encoding="utf-8"))
        meta = d["meta"]
        out.append({"feature": name, "device": "CPU", "build_seconds": d["seconds"],
                    "n_features": meta.get("n_features"), "analyzer": meta.get("analyzer"),
                    "ngram_range": meta.get("ngram_range"),
                    "note": "обучение векторизатора на train и преобразование train/val/test; без предобработки P4"})
    for name in ("rubert", "sbert_ru", "sbert_multilingual"):
        d = json.loads((runs_dir / "gpu_full" / name / "completed.json").read_text(encoding="utf-8"))
        out.append({"feature": name, "device": "GPU (CUDA, float16)", "build_seconds": d["inference_seconds"],
                    "n_features": d["dimension"], "max_length": d["max_length"], "chunks": d["chunks"],
                    "peak_vram_mb": d["peak_vram_mb"],
                    "note": "инференс замороженной модели по всем 47 139 отзывам; длинные тексты разбиты на фрагменты"})
    return out


def _sorted(df: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    d = df.copy()
    d["class_weight"] = d["class_weight"].fillna("none")
    return d.sort_values(key).reset_index(drop=True)


def check(registry: pd.DataFrame, final: pd.DataFrame, out: Path) -> bool:
    ok = True
    pub = pd.read_csv(out / "registry.csv")
    a, b = _sorted(registry, KEY), _sorted(pub, KEY)
    same_keys = len(a) == len(b) and a[KEY].astype(str).equals(b[KEY].astype(str))
    same_vals = same_keys and all(
        np.allclose(a[c].astype(float), b[c].astype(float), rtol=1e-12, atol=1e-12)
        for c in ["primary_score", "n_train", "n_eval", "fit_seconds", "predict_seconds"]
    ) and a.converged.astype(bool).equals(b.converged.astype(bool))
    print(f"registry.csv: строк {len(a)} / {len(b)}, ключи совпадают={same_keys}, значения совпадают={same_vals}")
    ok &= bool(same_vals)

    pubf = pd.read_csv(out / "final_validation_selected.csv")
    k2 = ["feature", "task", "aspect", "classifier", "class_weight", "C"]
    fa, fb = _sorted(final, k2), _sorted(pubf, k2)
    same_f = (len(fa) == len(fb) and fa[k2].astype(str).equals(fb[k2].astype(str))
              and np.allclose(fa.val_score, fb.val_score, atol=1e-12)
              and np.allclose(fa.test_score, fb.test_score, atol=1e-12))
    print(f"final_validation_selected.csv: строк {len(fa)} / {len(fb)}, совпадает={same_f}")
    ok &= bool(same_f)
    return ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "artifacts" / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis_data")
    parser.add_argument("--check", action="store_true", help="только сравнить с опубликованными таблицами")
    parser.add_argument("--feature-costs", action="store_true", help="записать только feature_costs.json")
    args = parser.parse_args()

    if args.feature_costs:
        costs = feature_costs(args.runs_dir)
        (args.out / "feature_costs.json").write_text(json.dumps(costs, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"feature_costs.json: {len(costs)} представлений")
        return 0

    registry = collect(args.runs_dir)
    final = select_final(registry)
    if args.check:
        return 0 if check(registry, final, args.out) else 1

    args.out.mkdir(parents=True, exist_ok=True)
    registry.to_csv(args.out / "registry.csv", index=False, encoding="utf-8-sig")
    final.to_csv(args.out / "final_validation_selected.csv", index=False, encoding="utf-8-sig")
    test_comparison(final).to_csv(args.out / "test_comparison.csv", index=False, encoding="utf-8-sig")
    print(f"registry={len(registry)} final={len(final)} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
