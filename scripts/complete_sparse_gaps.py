"""Complete remaining char/hybrid CORE experiments under tight RAM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import TEXT_COLUMN, load_config, set_thread_env
from src.data_loader import load_raw_dataframe, prepare_dataframe
from src.experiment_meta import integrity_payload, profile_dirs
from src.features import build_char_tfidf, build_hybrid_tfidf, build_word_tfidf
from src.preprocessing import apply_preprocessing
from src.resource_monitor import check_memory, format_snapshot, release_memory, snapshot
from src.runtime import activate_profile
from src import runtime
from src.training import experiment_id, is_completed, train_and_evaluate
from src.validation import load_splits, make_splits, subset_by_ids


def main() -> int:
    set_thread_env(2)
    cfg = load_config("standard")
    activate_profile("standard")
    dirs = profile_dirs("standard")
    df = prepare_dataframe(load_raw_dataframe())
    splits = load_splits(dirs["splits"])
    runtime.set_integrity(integrity_payload(profile="standard", stage="sparse_gapfill", cfg=cfg, splits=splits))
    prep = "P4"
    if (dirs["tables"] / "best_preprocessing.json").exists():
        prep = json.loads((dirs["tables"] / "best_preprocessing.json").read_text(encoding="utf-8")).get("best", "P4")

    print(format_snapshot(snapshot()), flush=True)
    train_df = subset_by_ids(df, splits["train"])
    val_df = subset_by_ids(df, splits["val"])
    test_df = subset_by_ids(df, splits["test"])
    print(f"prep={prep} building texts...", flush=True)
    tr = apply_preprocessing(train_df[TEXT_COLUMN].tolist(), prep)
    va = apply_preprocessing(val_df[TEXT_COLUMN].tolist(), prep)
    te = apply_preprocessing(test_df[TEXT_COLUMN].tolist(), prep)

    feats = cfg["features"]
    # Char first (smaller than hybrid)
    char = build_char_tfidf(
        tr, va, te,
        max_features=int(feats.get("char_max_features", 60000)),
        ngram_range=tuple(feats.get("char_ngram_range", [3, 5])),
        analyzer="char_wb",
        min_df=3, max_df=0.95, sublinear_tf=True, dtype="float32",
    )
    print(f"char dim={char.meta['n_features']}", flush=True)

    pairs = []
    for aspect in cfg.get("detection_aspects", ["general", "food", "interior", "service"]):
        pairs.append((aspect, "detection"))
    for aspect in cfg.get("sentiment_aspects", ["food", "interior", "service"]):
        pairs.append((aspect, "sentiment"))

    def run_bundle(name, bundle, classifiers):
        results = []
        for aspect, task in pairs:
            y_tr = train_df[f"{aspect}_{task}"].to_numpy(dtype=float)
            y_va = val_df[f"{aspect}_{task}"].to_numpy(dtype=float)
            for clf in classifiers:
                ok, snap = check_memory(1.0)
                print(f"{name} {aspect}/{task}/{clf} RAM={snap.ram_available_gb:.2f}", flush=True)
                if not ok:
                    release_memory()
                    ok, snap = check_memory(0.9)
                    if not ok:
                        print("skip low mem", flush=True)
                        continue
                exp = experiment_id(
                    profile="standard", stage="sparse", prep=prep, feat=name,
                    clf=clf, cw=None, C=1.0, aspect=aspect, task=task, split="val", seed=42,
                )
                if is_completed(exp):
                    print(f"skip completed {exp}", flush=True)
                    continue
                payload = train_and_evaluate(
                    exp_id=exp, task=task, aspect=aspect,
                    X_train=bundle.X_train, y_train=y_tr,
                    X_eval=bundle.X_val, y_eval=y_va,
                    classifier=clf, class_weight=None, C=1.0, max_iter=2000,
                    random_state=42, n_jobs=1, split_name="val",
                    meta={"preprocessing": prep, "features": name, "feature_meta": bundle.meta},
                    resume=True, eval_ids=val_df["review_id"].to_numpy(),
                )
                results.append(payload)
                print(f"  {payload.get('status')} score={payload.get('primary_score')}", flush=True)
                release_memory()
        return results

    run_bundle("char_tfidf", char, ["logreg", "linearsvc"])
    release_memory()

    ok, snap = check_memory(1.0)
    print(f"before hybrid {format_snapshot(snap)}", flush=True)
    if ok:
        word = build_word_tfidf(
            tr, va, te,
            max_features=int(feats.get("word_max_features", 50000)),
            ngram_range=(1, 2), min_df=3, max_df=0.95, sublinear_tf=True, dtype="float32",
        )
        hybrid = build_hybrid_tfidf(word, char)
        del word
        release_memory()
        print(f"hybrid dim={hybrid.meta['n_features']}", flush=True)
        run_bundle("hybrid_tfidf", hybrid, ["logreg", "linearsvc"])
        del hybrid
    else:
        print("hybrid skipped: low memory", flush=True)
    del char, tr, va, te
    release_memory()
    print("gapfill done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
