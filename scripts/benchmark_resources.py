"""Resource benchmark on nested 5k/10k train subsets (local CPU)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import TEXT_COLUMN, ensure_directories, set_thread_env
from src.data_loader import load_raw_dataframe, prepare_dataframe
from src.features import build_char_tfidf, build_fasttext, build_hybrid_tfidf, build_word_tfidf
from src.preprocessing import apply_preprocessing
from src.resource_monitor import check_memory, format_snapshot, release_memory, snapshot
from src.runtime import activate_profile
from src.experiment_meta import profile_dirs
from src.validation import load_splits, make_splits, subset_by_ids
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


def _peak_track(fn):
    before = snapshot()
    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0
    after = snapshot()
    return result, {
        "wall_sec": elapsed,
        "rss_before_gb": before.process_rss_gb,
        "rss_after_gb": after.process_rss_gb,
        "rss_delta_gb": after.process_rss_gb - before.process_rss_gb,
        "ram_available_min_obs_gb": min(before.ram_available_gb, after.ram_available_gb),
        "ram_available_after_gb": after.ram_available_gb,
    }


def run_for_n(n: int, prep: str = "P1") -> dict:
    activate_profile("standard")
    set_thread_env(2)
    ensure_directories()
    tables = profile_dirs("standard")["tables"]
    splits_dir = profile_dirs("standard")["splits"]

    df = prepare_dataframe(load_raw_dataframe())
    if (splits_dir / "train_ids.npy").exists():
        splits = load_splits(splits_dir)
    else:
        splits = make_splits(df, save=True, splits_dir=splits_dir, tables_dir=tables, profile="standard")

    train_df = subset_by_ids(df, splits["train"]).sort_values("review_id").reset_index(drop=True)
    val_df = subset_by_ids(df, splits["val"]).reset_index(drop=True)
    n = min(n, len(train_df))
    # Nested deterministic subset via fixed permutation (5k ⊂ 10k ⊂ ...).
    rng = np.random.RandomState(42)
    order = rng.permutation(len(train_df))
    sub = train_df.iloc[order[:n]].reset_index(drop=True)
    val_small = val_df.sample(n=min(1500, len(val_df)), random_state=42).reset_index(drop=True)

    ok, snap = check_memory(1.5)
    report = {
        "n_train_subset": n,
        "n_val": len(val_small),
        "prep": prep,
        "resources_start": snap.to_dict(),
        "memory_ok_start": ok,
        "steps": {},
    }
    if not ok:
        report["aborted"] = "insufficient free RAM at start"
        return report

    def lemma_step():
        return apply_preprocessing(sub[TEXT_COLUMN].tolist(), prep)

    texts_tr, meta = _peak_track(lemma_step)
    report["steps"]["preprocess"] = meta
    texts_va = apply_preprocessing(val_small[TEXT_COLUMN].tolist(), prep)
    release_memory()

    def word_step():
        return build_word_tfidf(
            texts_tr,
            texts_va,
            texts_va,
            max_features=50000,
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.95,
            sublinear_tf=True,
            dtype="float32",
        )

    word, meta = _peak_track(word_step)
    report["steps"]["word_tfidf"] = {
        **meta,
        "n_features": word.meta["n_features"],
        "nnz": word.meta["nnz_train"],
        "fit_sec": word.meta["fit_sec"],
        "transform_sec": word.meta["transform_sec"],
    }
    release_memory()

    ok, snap = check_memory(1.5)
    report["steps"]["before_char"] = {"memory_ok": ok, **snap.to_dict()}
    if ok:
        def char_step():
            return build_char_tfidf(
                texts_tr,
                texts_va,
                texts_va,
                max_features=80000,
                ngram_range=(3, 5),
                analyzer="char_wb",
                min_df=3,
                max_df=0.95,
                sublinear_tf=True,
                dtype="float32",
            )

        char, meta = _peak_track(char_step)
        report["steps"]["char_tfidf"] = {
            **meta,
            "n_features": char.meta["n_features"],
            "nnz": char.meta["nnz_train"],
            "fit_sec": char.meta["fit_sec"],
        }

        def hybrid_step():
            return build_hybrid_tfidf(word, char)

        hybrid, meta = _peak_track(hybrid_step)
        report["steps"]["hybrid_tfidf"] = {
            **meta,
            "n_features": hybrid.meta["n_features"],
            "nnz": hybrid.meta["nnz_train"],
        }
        del char, hybrid
        release_memory()
    else:
        report["steps"]["char_tfidf"] = {"skipped": "low_memory"}
        report["steps"]["hybrid_tfidf"] = {"skipped": "low_memory"}

    # classifiers on word features, food detection
    y = sub["food_detection"].to_numpy(dtype=float)
    yv = val_small["food_detection"].to_numpy(dtype=float)
    mtr = ~np.isnan(y)
    mva = ~np.isnan(yv)

    def logreg_step():
        clf = LogisticRegression(max_iter=1000, solver="saga", n_jobs=1, random_state=42)
        t0 = time.perf_counter()
        clf.fit(word.X_train[mtr], y[mtr].astype(int))
        train_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        clf.predict(word.X_val[mva])
        infer_sec = time.perf_counter() - t1
        return {"train_sec": train_sec, "inference_sec": infer_sec}

    out, meta = _peak_track(logreg_step)
    report["steps"]["logreg_word"] = {**meta, **out}

    def svc_step():
        clf = LinearSVC(max_iter=2000, dual="auto", random_state=42)
        t0 = time.perf_counter()
        clf.fit(word.X_train[mtr], y[mtr].astype(int))
        train_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        clf.predict(word.X_val[mva])
        infer_sec = time.perf_counter() - t1
        return {"train_sec": train_sec, "inference_sec": infer_sec}

    out, meta = _peak_track(svc_step)
    report["steps"]["linearsvc_word"] = {**meta, **out}
    del word
    release_memory()

    ok, snap = check_memory(1.5)
    if ok and n <= 10000:
        def ft_step():
            return build_fasttext(
                texts_tr,
                texts_va,
                texts_va,
                vector_size=100,
                epochs=5 if n >= 10000 else 5,
                bucket=100000,
                min_count=3,
                seed=42,
                workers=1,
            )

        ft, meta = _peak_track(ft_step)
        report["steps"]["fasttext"] = {
            **meta,
            "n_features": ft.meta["n_features"],
            "fit_sec": ft.meta["fit_sec"],
            "coverage_train": ft.meta["coverage_train"],
        }
        del ft
        release_memory()
    else:
        report["steps"]["fasttext"] = {"skipped": "low_memory_or_policy"}

    # cache sizes
    cache_dir = profile_dirs("standard")["cache"]
    lemma = Path(profile_dirs("standard")["lemma_cache"]) / "lemma_cache.json"
    report["disk_cache_bytes"] = {
        "profile_cache_dir": sum(p.stat().st_size for p in cache_dir.rglob("*") if p.is_file()) if cache_dir.exists() else 0,
        "lemma_cache": lemma.stat().st_size if lemma.exists() else 0,
    }
    report["resources_end"] = snapshot().to_dict()
    return report


def extrapolate(bench: dict) -> dict:
    """Non-linear-aware forecast for full ~33k train rows."""
    n = bench["n_train_subset"]
    # Use ratio with sublinear dampening for TF-IDF/FastText
    steps = bench.get("steps", {})
    forecast = {}
    target = 33000  # approx full train size at 70% of 47139
    ratio = target / max(n, 1)

    def damp(sec, alpha=0.85):
        if sec is None:
            return None
        return float(sec) * (ratio ** alpha)

    for key in ("preprocess", "word_tfidf", "char_tfidf", "hybrid_tfidf", "fasttext", "logreg_word", "linearsvc_word"):
        st = steps.get(key) or {}
        if st.get("skipped"):
            forecast[key] = st
            continue
        wall = st.get("wall_sec")
        forecast[key] = {
            "measured_n": n,
            "measured_wall_sec": wall,
            "forecast_full_train_sec": damp(wall),
            "rss_after_gb": st.get("rss_after_gb"),
        }
    # Stage-level rollup for CORE
    core_sec = 0.0
    # ablation ~5 * preprocess+word+logreg on 3 aspects*2 tasks roughly
    prep = forecast.get("preprocess", {}).get("forecast_full_train_sec") or 0
    word = forecast.get("word_tfidf", {}).get("forecast_full_train_sec") or 0
    char = forecast.get("char_tfidf", {}).get("forecast_full_train_sec") or 0
    hybrid = forecast.get("hybrid_tfidf", {}).get("forecast_full_train_sec") or 0
    ft = forecast.get("fasttext", {}).get("forecast_full_train_sec") or 0
    lr = forecast.get("logreg_word", {}).get("forecast_full_train_sec") or 0
    svc = forecast.get("linearsvc_word", {}).get("forecast_full_train_sec") or 0
    # Controlled CORE estimate (not cartesian):
    # prep ablation 5 variants * (preprocess + word + ~8 clf fits)
    # sparse: word/char/hybrid * models
    est = (
        5 * (prep + word + 8 * (lr + svc) / 2)
        + (word + 12 * (lr + svc) / 2)
        + (char + 8 * (lr + svc) / 2)
        + (hybrid + 8 * (lr + svc) / 2)
        + (ft + word * 0.3 + 8 * (lr + svc) / 2)  # w2v ~ similar order to ft lighter
        + (ft + 8 * (lr + svc) / 2)
        + (word + 8 * (lr + svc) / 2)  # imbalance
        + (word + 6 * (lr + svc) / 2)  # final
    )
    core_sec = float(est)
    forecast["core_wall_hours_estimate"] = core_sec / 3600.0
    forecast["assumptions"] = {
        "full_train_approx": target,
        "scaling": "sublinear wall * ratio^0.85 for heavy steps",
        "note": "Estimate, not guarantee; memory pressure may force feature reductions.",
    }
    return forecast


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[5000, 10000])
    parser.add_argument("--prep", default="P1")
    args = parser.parse_args()
    set_thread_env(2)
    activate_profile("standard")
    tables = profile_dirs("standard")["tables"]

    print(format_snapshot(snapshot()))
    all_reports = []
    for n in args.sizes:
        print(f"\n=== BENCH n={n} ===")
        rep = run_for_n(n, prep=args.prep)
        rep["forecast_from_this"] = extrapolate(rep)
        all_reports.append(rep)
        path = tables / f"resource_benchmark_{n}.json"
        path.write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"wrote {path}")
        print(f"core_hours≈{rep['forecast_from_this'].get('core_wall_hours_estimate')}")
        release_memory()

    summary = {
        "benchmarks": all_reports,
        "recommended_start_params": {
            "n_jobs": 1,
            "workers": 1,
            "blas_threads": 2,
            "tfidf_dtype": "float32",
            "word_max_features": 50000,
            "char_max_features": 80000 if all_reports[-1]["steps"].get("char_tfidf", {}).get("wall_sec") else 40000,
            "w2v_vector_size": 100,
            "ft_vector_size": 100,
            "ft_bucket": 100000,
            "min_free_ram_gb": 1.5,
        },
    }
    # Prefer forecast from larger bench
    best = all_reports[-1]["forecast_from_this"]
    summary["forecast_standard_core_hours"] = best.get("core_wall_hours_estimate")
    out = tables / "resource_benchmark_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nSUMMARY wrote {out}")
    print(f"forecast_core_hours={summary['forecast_standard_core_hours']}")
    return 0


if __name__ == "__main__":
    # fix invalid character in extrapolate
    raise SystemExit(main())
