"""Sequential experiment runner: smoke / standard / research (local-only)."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import (
    fit_majority,
    fit_stratified_dummy,
    rule_predict_detection,
    rule_predict_sentiment,
)
from src.config import (
    ASPECTS,
    PROCESSED_DIR,
    TEXT_COLUMN,
    ensure_directories,
    get_random_state,
    load_config,
    set_thread_env,
)
from src.experiment_meta import integrity_payload, profile_dirs, split_hash
from src.runtime import activate_profile
from src import runtime
from src.data_loader import (
    get_label_series,
    load_raw_dataframe,
    prepare_dataframe,
    sample_subset,
    update_passport_stats,
)
from src.evaluation import (
    compute_detection_metrics,
    compute_sentiment_metrics,
    primary_score,
)
from src.features import (
    build_char_tfidf,
    build_fasttext,
    build_hybrid_tfidf,
    build_word2vec,
    build_word_tfidf,
)
from src.preprocessing import PREPROCESSORS, apply_preprocessing, preprocessing_examples
from src.resource_monitor import check_memory, format_snapshot, release_memory, snapshot, timed_stage
from src.training import experiment_id, is_completed, result_path, train_and_evaluate, atomic_write_json
from src.validation import (
    check_general_detection_viable,
    load_splits,
    make_splits,
    subset_by_ids,
    validate_schema,
)
from src.visualization import (
    plot_aspect_cooccurrence,
    plot_detection_balance,
    plot_score_distributions,
    plot_sentiment_balance,
    plot_text_lengths,
)
from src.error_analysis import collect_errors, save_error_report


def _cfg_features(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("features", {})


def _tables() -> Path:
    return Path(runtime.get("tables"))


def _prepare_data(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    ensure_directories()
    tables = _tables()
    splits_dir = Path(runtime.get("splits"))
    df_raw = load_raw_dataframe()
    update_passport_stats(df_raw)
    df = prepare_dataframe(df_raw)
    max_rows = cfg.get("data", {}).get("max_rows")
    df = sample_subset(df, max_rows, random_state=get_random_state(cfg))
    issues = validate_schema(df)
    (tables / "schema_issues.json").write_text(
        json.dumps({"issues": issues}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    general_info = check_general_detection_viable(df)
    (tables / "general_detection_viability.json").write_text(
        json.dumps(general_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    split_cfg = cfg.get("split", {})
    splits = make_splits(
        df,
        train_ratio=float(split_cfg.get("train_ratio", 0.7)),
        val_ratio=float(split_cfg.get("val_ratio", 0.15)),
        test_ratio=float(split_cfg.get("test_ratio", 0.15)),
        random_state=get_random_state(cfg),
        save=True,
        splits_dir=splits_dir,
        tables_dir=tables,
        profile=str(cfg.get("profile")),
    )
    runtime.set_integrity(
        integrity_payload(
            profile=str(cfg.get("profile")),
            stage="data_validation",
            cfg=cfg,
            splits=splits,
        )
    )
    out_path = PROCESSED_DIR / f"reviews_{cfg.get('profile', 'run')}.parquet"
    # Original aspect columns may mix int/str ("-"); keep numeric score columns only.
    save_df = df.copy()
    for aspect in ASPECTS:
        if aspect in save_df.columns:
            save_df[aspect] = save_df[f"{aspect}_score"]
    save_df.to_parquet(out_path, index=False)
    return df, splits


def _texts(df: pd.DataFrame, variant: str) -> list[str]:
    return apply_preprocessing(df[TEXT_COLUMN].tolist(), variant)


def _labels(df: pd.DataFrame, aspect: str, task: str) -> np.ndarray:
    s = get_label_series(df, aspect, task)
    return s.to_numpy(dtype=float)


def stage_data_validation(cfg: dict[str, Any], ctx: dict[str, Any]) -> None:
    with timed_stage("data_validation", min_free_gb=cfg.get("min_free_ram_gb", 1.5)):
        df, splits = _prepare_data(cfg)
        ctx["df"] = df
        ctx["splits"] = splits
        print(f"[data] n={len(df)} train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
        print(f"[data] general detection: {check_general_detection_viable(df)}")


def stage_eda(cfg: dict[str, Any], ctx: dict[str, Any]) -> None:
    with timed_stage("eda", min_free_gb=None):
        df = ctx["df"]
        paths = [
            plot_score_distributions(df),
            plot_detection_balance(df),
            plot_sentiment_balance(df),
            plot_text_lengths(df),
            plot_aspect_cooccurrence(df),
        ]
        # Sample preprocessing examples
        sample_text = str(df.iloc[0][TEXT_COLUMN])
        examples = preprocessing_examples(sample_text)
        (_tables() / "preprocessing_examples.json").write_text(
            json.dumps({"source": sample_text[:1000], "variants": examples}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # Basic stats table
        stats = {
            "n": len(df),
            "mean_chars": float(df[TEXT_COLUMN].astype(str).str.len().mean()),
            "median_chars": float(df[TEXT_COLUMN].astype(str).str.len().median()),
            "detection_rates": {
                a: float(df[f"{a}_detection"].dropna().mean()) for a in ASPECTS
            },
            "sentiment_class_counts": {
                a: df[f"{a}_sentiment"].dropna().astype(int).value_counts().to_dict() for a in ASPECTS
            },
        }
        (_tables() / "eda_summary.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        print(f"[eda] figures={len(paths)}")


def _run_baseline_task(
    cfg: dict[str, Any],
    df: pd.DataFrame,
    splits: dict[str, np.ndarray],
    aspect: str,
    task: str,
    split_name: str,
    resume: bool,
) -> list[dict[str, Any]]:
    train_df = subset_by_ids(df, splits["train"])
    eval_df = subset_by_ids(df, splits[split_name])
    y_train = _labels(train_df, aspect, task)
    y_eval = _labels(eval_df, aspect, task)
    mask_tr = ~np.isnan(y_train)
    mask_ev = ~np.isnan(y_eval)
    y_tr = y_train[mask_tr].astype(int)
    y_ev = y_eval[mask_ev].astype(int)
    texts_ev = eval_df.loc[mask_ev, TEXT_COLUMN].astype(str).tolist()
    results = []

    # Skip degenerate detection for general if needed
    if task == "detection" and aspect == "general" and len(np.unique(y_tr)) < 2:
        return results

    for kind in ("majority", "rule", "dummy"):
        exp = experiment_id(
            profile=cfg.get("profile"),
            stage="baseline",
            kind=kind,
            aspect=aspect,
            task=task,
            split=split_name,
            seed=get_random_state(cfg),
        )
        if resume and is_completed(exp):
            results.append(json.loads(result_path(exp).read_text(encoding="utf-8")))
            continue
        if kind == "majority":
            model = fit_majority(y_tr)
            y_pred = model.predict(len(y_ev))
        elif kind == "rule":
            if task == "detection":
                y_pred = rule_predict_detection(texts_ev, aspect)
            else:
                y_pred = rule_predict_sentiment(texts_ev, aspect)
        else:
            clf = fit_stratified_dummy(y_tr, random_state=get_random_state(cfg))
            y_pred = clf.predict(np.zeros((len(y_ev), 1)))

        metrics = (
            compute_detection_metrics(y_ev, y_pred)
            if task == "detection"
            else compute_sentiment_metrics(y_ev, y_pred)
        )
        payload = {
            "experiment_id": exp,
            "stage": "baseline",
            "kind": kind,
            "aspect": aspect,
            "task": task,
            "split": split_name,
            "status": "COMPLETED",
            "metrics": metrics,
            "primary_score": primary_score(task, metrics),
            "n_train": int(len(y_tr)),
            "n_eval": int(len(y_ev)),
        }
        atomic_write_json(result_path(exp), payload)
        results.append(payload)
    return results


def stage_baselines(cfg: dict[str, Any], ctx: dict[str, Any], resume: bool) -> None:
    with timed_stage("baselines", min_free_gb=cfg.get("min_free_ram_gb", 1.5)):
        df, splits = ctx["df"], ctx["splits"]
        all_rows = []
        for aspect, task in _aspect_tasks(cfg, df):
            rows = _run_baseline_task(cfg, df, splits, aspect, task, "val", resume)
            all_rows.extend(rows)
            print(f"[baselines] {aspect}/{task}: {len(rows)} baselines")
        (_tables() / "baselines_val.json").write_text(
            json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def _aspect_tasks(cfg: dict[str, Any], df: pd.DataFrame) -> list[tuple[str, str]]:
    """Build (aspect, task) pairs with general 3-class sentiment excluded from CORE."""
    det_aspects = cfg.get("detection_aspects", cfg.get("aspects", list(ASPECTS)))
    sent_aspects = cfg.get("sentiment_aspects", ["food", "interior", "service"])
    pairs = []
    for task in cfg.get("tasks", ["detection", "sentiment"]):
        aspects = det_aspects if task == "detection" else sent_aspects
        for aspect in aspects:
            if task == "detection" and aspect == "general":
                if not check_general_detection_viable(df)["viable"]:
                    continue
            if task == "sentiment" and aspect == "general":
                # 3-class general is not comparable (no scores 6–10); optional EXTENDED only.
                if not cfg.get("include_general_3class_sentiment", False):
                    continue
            pairs.append((aspect, task))
    return pairs


def _fit_eval_matrix(
    cfg: dict[str, Any],
    *,
    stage: str,
    prep: str,
    feat_name: str,
    bundle,
    df: pd.DataFrame,
    splits: dict[str, np.ndarray],
    resume: bool,
    classifiers: list[str] | None = None,
    class_weights: list[Any] | None = None,
    split_name: str = "val",
) -> list[dict[str, Any]]:
    train_df = subset_by_ids(df, splits["train"])
    eval_df = subset_by_ids(df, splits[split_name])
    feats = _cfg_features(cfg)
    models_cfg = cfg.get("models", {})
    if classifiers is None:
        if feat_name in {"w2v", "fasttext"}:
            classifiers = models_cfg.get("classifiers_dense", models_cfg.get("classifiers", ["logreg", "linearsvc"]))
        else:
            classifiers = models_cfg.get(
                "classifiers_sparse", models_cfg.get("classifiers", ["logreg", "linearsvc", "mnb", "cnb"])
            )
    if class_weights is None:
        class_weights = models_cfg.get(
            "class_weight_core", models_cfg.get("class_weight", [None])
        )
    C_values = models_cfg.get("C_values", [1.0])
    # For smoke / speed: use first C only unless research
    if cfg.get("profile") == "smoke":
        C_values = [C_values[0]]

    results = []
    pairs = _aspect_tasks(cfg, df)
    total = max(1, len(pairs) * len(classifiers) * len(class_weights) * len(C_values))
    done = 0
    t_stage = __import__("time").perf_counter()
    for aspect, task in pairs:
        y_train = _labels(train_df, aspect, task)
        y_eval = _labels(eval_df, aspect, task)
        for clf_name in classifiers:
            # Skip NB on dense embeddings
            if clf_name in {"mnb", "cnb"} and feat_name in {"w2v", "fasttext"}:
                continue
            for cw in class_weights:
                for C in C_values:
                    # class_weight irrelevant for NB — run once
                    if clf_name in {"mnb", "cnb"} and cw not in (None, "null", None):
                        if cw is not None and cw != "null":
                            continue
                    ok_mem, snap_mem = check_memory(cfg.get("min_free_ram_gb", 1.5))
                    if not ok_mem:
                        print(
                            f"[MEM-GUARD] available={snap_mem.ram_available_gb:.2f}GB < reserve; "
                            f"stopping matrix early at {done}/{total}"
                        )
                        return results
                    exp = experiment_id(
                        profile=cfg.get("profile"),
                        stage=stage,
                        prep=prep,
                        feat=feat_name,
                        clf=clf_name,
                        cw=cw,
                        C=C,
                        aspect=aspect,
                        task=task,
                        split=split_name,
                        seed=get_random_state(cfg),
                    )
                    payload = train_and_evaluate(
                        exp_id=exp,
                        task=task,
                        aspect=aspect,
                        X_train=bundle.X_train,
                        y_train=y_train,
                        X_eval=bundle.X_val if split_name == "val" else bundle.X_test,
                        y_eval=y_eval,
                        classifier=clf_name,
                        class_weight=None if cw in (None, "null") else cw,
                        C=float(C),
                        max_iter=int(models_cfg.get("max_iter", 2000)),
                        random_state=get_random_state(cfg),
                        n_jobs=int(cfg.get("n_jobs", 1)),
                        split_name=split_name,
                        meta={
                            "preprocessing": prep,
                            "features": feat_name,
                            "feature_meta": bundle.meta,
                        },
                        resume=resume,
                        eval_ids=eval_df["review_id"].to_numpy(),
                    )
                    results.append(payload)
                    done += 1
                    status = payload.get("status")
                    score = payload.get("primary_score")
                    elapsed = __import__("time").perf_counter() - t_stage
                    eta = (elapsed / done) * (total - done) if done else 0
                    if done == 1 or done == total or done % 4 == 0 or status != "COMPLETED":
                        print(
                            f"  [{status}] {done}/{total} ({100*done/total:.0f}%) "
                            f"{exp} {aspect}/{task} {clf_name} cw={cw} score={score} "
                            f"elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m "
                            f"RAM={snap_mem.ram_available_gb:.2f}G rss={snap_mem.process_rss_gb:.2f}G"
                        )
                    release_memory()
    return results


def stage_preprocessing_ablation(cfg: dict[str, Any], ctx: dict[str, Any], resume: bool) -> None:
    with timed_stage("preprocessing_ablation", min_free_gb=None):
        df, splits = ctx["df"], ctx["splits"]
        feats = _cfg_features(cfg)
        train_df = subset_by_ids(df, splits["train"])
        val_df = subset_by_ids(df, splits["val"])
        test_df = subset_by_ids(df, splits["test"])
        variants = cfg.get("preprocessing", {}).get("variants", list(PREPROCESSORS))
        # Fixed model: word TF-IDF + logreg (controlled ablation)
        all_rows = []
        for prep in variants:
            release_memory()
            ok, snap = check_memory(max(1.0, float(cfg.get("min_free_ram_gb", 1.5)) - 0.3))
            print(f"[prep] {prep} | {format_snapshot(snap)}", flush=True)
            if not ok:
                print(f"[prep] {prep}: low memory — GC retry", flush=True)
                release_memory()
                __import__("time").sleep(2)
                ok, snap = check_memory(1.0)
                if not ok:
                    print(f"[prep] {prep}: SKIP this variant (RAM)", flush=True)
                    continue
            tr = apply_preprocessing(train_df[TEXT_COLUMN].tolist(), prep)
            va = apply_preprocessing(val_df[TEXT_COLUMN].tolist(), prep)
            te = apply_preprocessing(test_df[TEXT_COLUMN].tolist(), prep)
            bundle = build_word_tfidf(
                tr,
                va,
                te,
                max_features=int(feats.get("word_max_features", 50000)),
                ngram_range=tuple(feats.get("word_ngram_range", [1, 2])),
                min_df=int(feats.get("min_df", 3)),
                max_df=float(feats.get("max_df", 0.95)),
                sublinear_tf=bool(feats.get("sublinear_tf", True)),
                dtype=str(feats.get("tfidf_dtype", "float32")),
            )
            rows = _fit_eval_matrix(
                cfg,
                stage="prep_ablation",
                prep=prep,
                feat_name="word_tfidf",
                bundle=bundle,
                df=df,
                splits=splits,
                resume=resume,
                classifiers=["logreg"],
                class_weights=[None],
            )
            all_rows.extend(rows)
            del bundle, tr, va, te
            release_memory()
        (_tables() / "preprocessing_ablation.json").write_text(
            json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        completed = [r for r in all_rows if r.get("status") == "COMPLETED"]
        scores = {}
        for p in variants:
            vals = [
                r["primary_score"]
                for r in completed
                if r.get("meta", {}).get("preprocessing") == p and r.get("primary_score") is not None
            ]
            scores[p] = float(np.mean(vals)) if vals else None
        complete_scores = {k: v for k, v in scores.items() if v is not None}
        ablation_complete = len(complete_scores) == len(variants)
        if complete_scores and ablation_complete:
            best = max(complete_scores, key=complete_scores.get)
        elif complete_scores:
            # Incomplete ablation: do not crown a winner; fall back to P1 if available else first done.
            best = "P1" if scores.get("P1") is not None else next(iter(complete_scores))
            print(
                f"[prep] WARNING incomplete ablation ({len(complete_scores)}/{len(variants)}); "
                f"temporary fallback best={best}",
                flush=True,
            )
        else:
            best = "P1"
        ctx["best_prep"] = best
        payload = {
            "best": best,
            "scores": scores,
            "ablation_complete": ablation_complete,
            "n_variants_done": len(complete_scores),
            "n_variants_total": len(variants),
        }
        (_tables() / "best_preprocessing.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[prep] best={best} ablation_complete={ablation_complete} scores={scores}", flush=True)


def _build_texts(df, splits, prep):
    train_df = subset_by_ids(df, splits["train"])
    val_df = subset_by_ids(df, splits["val"])
    test_df = subset_by_ids(df, splits["test"])
    tr = apply_preprocessing(train_df[TEXT_COLUMN].tolist(), prep)
    va = apply_preprocessing(val_df[TEXT_COLUMN].tolist(), prep)
    te = apply_preprocessing(test_df[TEXT_COLUMN].tolist(), prep)
    return tr, va, te


def stage_sparse_features(cfg: dict[str, Any], ctx: dict[str, Any], resume: bool) -> None:
    # Soft entry: retry GC; reduce char features if near reserve rather than aborting CORE.
    release_memory()
    reserve = float(cfg.get("min_free_ram_gb", 1.5))
    ok, snap = check_memory(reserve)
    if not ok:
        print(f"[sparse] low memory at entry ({format_snapshot(snap)}); retrying after GC")
        release_memory()
        __import__("time").sleep(2)
        ok, snap = check_memory(max(1.0, reserve - 0.3))
        if not ok:
            raise RuntimeError(
                f"Insufficient free RAM for sparse_features: {snap.ram_available_gb:.2f} GB"
            )
    with timed_stage("sparse_features", min_free_gb=None):
        df, splits = ctx["df"], ctx["splits"]
        prep = ctx.get("best_prep", "P1")
        feats = dict(_cfg_features(cfg))
        char_max = int(feats.get("char_max_features", 60000))
        if snap.ram_available_gb < reserve + 0.3:
            char_max = min(char_max, 40000)
            print(f"[sparse] reducing char_max_features -> {char_max} due to RAM headroom")
            (_tables() / "sparse_memory_adjustment.json").write_text(
                json.dumps(
                    {
                        "reason": "low_ram_headroom",
                        "char_max_features": char_max,
                        "ram_available_gb": snap.ram_available_gb,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        print(f"[sparse] building texts prep={prep}")
        tr, va, te = _build_texts(df, splits, prep)
        all_rows = []

        word = build_word_tfidf(
            tr,
            va,
            te,
            max_features=int(feats.get("word_max_features", 50000)),
            ngram_range=tuple(feats.get("word_ngram_range", [1, 2])),
            min_df=int(feats.get("min_df", 3)),
            max_df=float(feats.get("max_df", 0.95)),
            sublinear_tf=bool(feats.get("sublinear_tf", True)),
            dtype=str(feats.get("tfidf_dtype", "float32")),
        )
        print(f"[sparse] word_tfidf dim={word.meta['n_features']}", flush=True)
        all_rows.extend(
            _fit_eval_matrix(
                cfg, stage="sparse", prep=prep, feat_name="word_tfidf", bundle=word, df=df, splits=splits, resume=resume
            )
        )

        ok, snap = check_memory(max(1.0, reserve - 0.2))
        print(format_snapshot(snap), flush=True)
        if ok:
            char = build_char_tfidf(
                tr,
                va,
                te,
                max_features=char_max,
                ngram_range=tuple(feats.get("char_ngram_range", [3, 5])),
                analyzer=str(feats.get("char_analyzer", "char_wb")),
                min_df=int(feats.get("min_df", 3)),
                max_df=float(feats.get("max_df", 0.95)),
                sublinear_tf=bool(feats.get("sublinear_tf", True)),
                dtype=str(feats.get("tfidf_dtype", "float32")),
            )
            print(f"[sparse] char_tfidf dim={char.meta['n_features']}", flush=True)
            all_rows.extend(
                _fit_eval_matrix(
                    cfg,
                    stage="sparse",
                    prep=prep,
                    feat_name="char_tfidf",
                    bundle=char,
                    df=df,
                    splits=splits,
                    resume=resume,
                    classifiers=["logreg", "linearsvc"],
                )
            )
            # Free char-only eval pressure before hybrid: fit char models already done above.
            release_memory()
            ok2, snap2 = check_memory(max(1.0, reserve - 0.3))
            print(f"[sparse] before hybrid: {format_snapshot(snap2)}", flush=True)
            if ok2:
                # Build hybrid without retaining both large matrices longer than needed.
                hybrid = build_hybrid_tfidf(word, char)
                del char
                release_memory()
                print(f"[sparse] hybrid dim={hybrid.meta['n_features']}", flush=True)
                all_rows.extend(
                    _fit_eval_matrix(
                        cfg,
                        stage="sparse",
                        prep=prep,
                        feat_name="hybrid_tfidf",
                        bundle=hybrid,
                        df=df,
                        splits=splits,
                        resume=resume,
                        classifiers=["logreg", "linearsvc"],
                    )
                )
                del hybrid
            else:
                print("[sparse] skip hybrid due to low memory", flush=True)
                del char
        else:
            print("[sparse] skip char/hybrid due to low memory", flush=True)

        del word, tr, va, te
        release_memory()
        (_tables() / "sparse_features.json").write_text(
            json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def stage_dense_features(cfg: dict[str, Any], ctx: dict[str, Any], resume: bool) -> None:
    with timed_stage("dense_features", min_free_gb=cfg.get("min_free_ram_gb", 1.5)):
        df, splits = ctx["df"], ctx["splits"]
        prep = ctx.get("best_prep", "P1")
        feats = _cfg_features(cfg)
        tr, va, te = _build_texts(df, splits, prep)
        all_rows = []

        w2v = build_word2vec(
            tr,
            va,
            te,
            vector_size=int(feats.get("w2v_vector_size", 100)),
            window=int(feats.get("w2v_window", 5)),
            min_count=int(feats.get("w2v_min_count", 3)),
            epochs=int(feats.get("w2v_epochs", 10)),
            seed=get_random_state(cfg),
            workers=1,
        )
        print(f"[dense] w2v dim={w2v.meta['n_features']} cov={w2v.meta.get('coverage_train')}")
        all_rows.extend(
            _fit_eval_matrix(
                cfg,
                stage="dense",
                prep=prep,
                feat_name="w2v",
                bundle=w2v,
                df=df,
                splits=splits,
                resume=resume,
                classifiers=["logreg", "linearsvc"],
            )
        )
        del w2v
        release_memory()

        ok, snap = check_memory(cfg.get("min_free_ram_gb", 1.5))
        print(format_snapshot(snap))
        if ok:
            ft = build_fasttext(
                tr,
                va,
                te,
                vector_size=int(feats.get("ft_vector_size", 100)),
                window=5,
                min_count=int(feats.get("ft_min_count", 3)),
                epochs=int(feats.get("ft_epochs", 10)),
                bucket=int(feats.get("ft_bucket", 100000)),
                seed=get_random_state(cfg),
                workers=1,
            )
            print(f"[dense] fasttext dim={ft.meta['n_features']} cov={ft.meta.get('coverage_train')}")
            all_rows.extend(
                _fit_eval_matrix(
                    cfg,
                    stage="dense",
                    prep=prep,
                    feat_name="fasttext",
                    bundle=ft,
                    df=df,
                    splits=splits,
                    resume=resume,
                    classifiers=["logreg", "linearsvc"],
                )
            )
            del ft
        else:
            print("[dense] skip FastText due to low memory")

        del tr, va, te
        release_memory()
        (_tables() / "dense_features.json").write_text(
            json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def stage_class_imbalance(cfg: dict[str, Any], ctx: dict[str, Any], resume: bool) -> None:
    if cfg.get("profile") == "smoke":
        print("[imbalance] skipped in smoke (covered lightly in sparse)")
        return
    with timed_stage("class_imbalance", min_free_gb=cfg.get("min_free_ram_gb", 1.5)):
        df, splits = ctx["df"], ctx["splits"]
        prep = ctx.get("best_prep", "P1")
        feats = _cfg_features(cfg)
        tr, va, te = _build_texts(df, splits, prep)
        word = build_word_tfidf(
            tr,
            va,
            te,
            max_features=int(feats.get("word_max_features", 50000)),
            ngram_range=tuple(feats.get("word_ngram_range", [1, 2])),
            min_df=int(feats.get("min_df", 3)),
            max_df=float(feats.get("max_df", 0.95)),
            sublinear_tf=bool(feats.get("sublinear_tf", True)),
            dtype=str(feats.get("tfidf_dtype", "float32")),
        )
        rows = _fit_eval_matrix(
            cfg,
            stage="imbalance",
            prep=prep,
            feat_name="word_tfidf",
            bundle=word,
            df=df,
            splits=splits,
            resume=resume,
            classifiers=["logreg", "linearsvc"],
            class_weights=cfg.get("models", {}).get("class_weight_imbalance", [None, "balanced"]),
        )
        if not rows:
            # MEM-GUARD may stop the matrix before the first configuration;
            # an empty list must not be stored as a completed result.
            print("[imbalance] WARNING: no configurations were evaluated (low memory); "
                  "class_imbalance.json is not written")
        else:
            (_tables() / "class_imbalance.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        del word, tr, va, te
        release_memory()


def stage_learning_curves(cfg: dict[str, Any], ctx: dict[str, Any], resume: bool) -> None:
    fractions = cfg.get("learning_curve_fractions")
    if not fractions:
        print("[learning_curves] not configured for this profile")
        return
    with timed_stage("learning_curves", min_free_gb=cfg.get("min_free_ram_gb", 1.5)):
        df, splits = ctx["df"], ctx["splits"]
        prep = ctx.get("best_prep", "P1")
        feats = _cfg_features(cfg)
        train_df = subset_by_ids(df, splits["train"])
        val_df = subset_by_ids(df, splits["val"])
        va = apply_preprocessing(val_df[TEXT_COLUMN].tolist(), prep)
        # Use empty test placeholder same as val for builder API
        curve_rows = []
        rng = np.random.RandomState(get_random_state(cfg))
        order = rng.permutation(len(train_df))
        for frac in fractions:
            n = max(50, int(len(train_df) * float(frac)))
            sub = train_df.iloc[order[:n]]
            tr = apply_preprocessing(sub[TEXT_COLUMN].tolist(), prep)
            bundle = build_word_tfidf(
                tr,
                va,
                va,
                max_features=min(int(feats.get("word_max_features", 50000)), 30000),
                ngram_range=tuple(feats.get("word_ngram_range", [1, 2])),
                min_df=2,
                max_df=float(feats.get("max_df", 0.95)),
                sublinear_tf=True,
                dtype="float32",
            )
            # Manual train/eval on food detection & sentiment as representative
            for task in ("detection", "sentiment"):
                aspect = "food"
                y_train = _labels(sub, aspect, task)
                y_eval = _labels(val_df, aspect, task)
                exp = experiment_id(
                    profile=cfg.get("profile"),
                    stage="learning_curve",
                    frac=frac,
                    aspect=aspect,
                    task=task,
                    seed=get_random_state(cfg),
                )
                # Monkey-patch: train_and_evaluate expects X_val in bundle slots
                bundle.X_train = bundle.X_train
                payload = train_and_evaluate(
                    exp_id=exp,
                    task=task,
                    aspect=aspect,
                    X_train=bundle.X_train,
                    y_train=y_train,
                    X_eval=bundle.X_val,
                    y_eval=y_eval,
                    classifier="logreg",
                    class_weight=None,
                    C=1.0,
                    max_iter=1000,
                    random_state=get_random_state(cfg),
                    n_jobs=1,
                    split_name="val",
                    meta={"fraction": frac, "preprocessing": prep, "features": "word_tfidf"},
                    resume=resume,
                )
                curve_rows.append(payload)
            del bundle, tr
            release_memory()
        (_tables() / "learning_curves.json").write_text(
            json.dumps(curve_rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def _select_best_configs(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    """Pick best completed configs per (task, aspect) from metrics dir."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for path in Path(_tables()).glob("*.json"):
        if path.name in {"schema_issues.json", "eda_summary.json", "preprocessing_examples.json"}:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows = data if isinstance(data, list) else []
        for r in rows:
            if r.get("status") != "COMPLETED" or r.get("primary_score") is None:
                continue
            if r.get("split") not in (None, "val"):
                # baselines use split val; train payloads use split field
                if r.get("split") != "val":
                    continue
            key = (r.get("task"), r.get("aspect"))
            if key[0] is None or key[1] is None:
                continue
            cur = best.get(key)
            if cur is None or float(r["primary_score"]) > float(cur["primary_score"]):
                best[key] = r
    # Also scan metrics directory
    metrics_dir = Path(runtime.get("metrics"))

    for path in metrics_dir.glob("*.json"):
        if path.name == "registry.jsonl":
            continue
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if r.get("status") != "COMPLETED" or r.get("split") != "val":
            continue
        if r.get("primary_score") is None:
            continue
        key = (r.get("task"), r.get("aspect"))
        if key[0] is None or key[1] is None:
            continue
        cur = best.get(key)
        if cur is None or float(r["primary_score"]) > float(cur["primary_score"]):
            best[key] = r
    selected = list(best.values())
    (_tables() / "best_configs_val.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return selected


def stage_final_evaluation(cfg: dict[str, Any], ctx: dict[str, Any], resume: bool) -> None:
    with timed_stage("final_evaluation", min_free_gb=cfg.get("min_free_ram_gb", 1.5)):
        # For smoke: evaluate a compact set on test
        df, splits = ctx["df"], ctx["splits"]
        prep = ctx.get("best_prep", "P1")
        feats = _cfg_features(cfg)
        tr, va, te = _build_texts(df, splits, prep)
        word = build_word_tfidf(
            tr,
            va,
            te,
            max_features=int(feats.get("word_max_features", 50000)),
            ngram_range=tuple(feats.get("word_ngram_range", [1, 2])),
            min_df=int(feats.get("min_df", 3)),
            max_df=float(feats.get("max_df", 0.95)),
            sublinear_tf=True,
            dtype="float32",
        )
        # Remap: train_and_evaluate uses X_eval; for test pass X_test via temporary bundle fields
        # We call with split_name=test and pass X_test as X_eval by swapping in helper
        train_df = subset_by_ids(df, splits["train"])
        test_df = subset_by_ids(df, splits["test"])
        rows = []
        for aspect, task in _aspect_tasks(cfg, df):
            y_train = _labels(train_df, aspect, task)
            y_test = _labels(test_df, aspect, task)
            for clf_name in ("logreg", "linearsvc"):
                exp = experiment_id(
                    profile=cfg.get("profile"),
                    stage="final",
                    prep=prep,
                    feat="word_tfidf",
                    clf=clf_name,
                    aspect=aspect,
                    task=task,
                    split="test",
                    seed=get_random_state(cfg),
                )
                payload = train_and_evaluate(
                    exp_id=exp,
                    task=task,
                    aspect=aspect,
                    X_train=word.X_train,
                    y_train=y_train,
                    X_eval=word.X_test,
                    y_eval=y_test,
                    classifier=clf_name,
                    class_weight=None,
                    C=1.0,
                    max_iter=int(cfg.get("models", {}).get("max_iter", 2000)),
                    random_state=get_random_state(cfg),
                    n_jobs=1,
                    split_name="test",
                    meta={"preprocessing": prep, "features": "word_tfidf", "feature_meta": word.meta},
                    resume=resume,
                    save_model=True,
                    eval_ids=test_df["review_id"].to_numpy(),
                )
                rows.append(payload)
                print(f"[final] {aspect}/{task}/{clf_name}: {payload.get('status')} {payload.get('primary_score')}")
        (_tables() / "final_test.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        ctx["final_word_bundle"] = word
        ctx["final_rows"] = rows


def stage_error_analysis(cfg: dict[str, Any], ctx: dict[str, Any], resume: bool) -> None:
    with timed_stage("error_analysis", min_free_gb=None):
        df = ctx["df"]
        rows = ctx.get("final_rows") or []
        pred_root = Path(runtime.get("predictions"))
        for r in rows:
            if r.get("status") != "COMPLETED":
                continue
            exp = r["experiment_id"]
            pred_path = pred_root / f"{exp}.npz"
            if not pred_path.exists():
                continue
            data = np.load(pred_path)
            y_true, y_pred = data["y_true"], data["y_pred"]
            ids = data["ids"] if "ids" in data.files else np.arange(len(y_true))
            errors = collect_errors(
                df,
                aspect=r["aspect"],
                task=r["task"],
                y_true=y_true,
                y_pred=y_pred,
                ids=ids,
                max_examples=25,
            )
            save_error_report(f"{r['aspect']}_{r['task']}_{r.get('classifier', 'model')}", errors)
            print(f"[errors] {r['aspect']}/{r['task']}: {len(errors)} examples saved")


def stage_two_stage_pipeline(cfg: dict[str, Any], ctx: dict[str, Any], resume: bool) -> None:
    """Compare oracle sentiment vs pipeline with predicted detection."""
    if cfg.get("profile") == "smoke":
        # Still run a lightweight version
        pass
    with timed_stage("two_stage_pipeline", min_free_gb=cfg.get("min_free_ram_gb", 1.5)):
        df, splits = ctx["df"], ctx["splits"]
        prep = ctx.get("best_prep", "P1")
        feats = _cfg_features(cfg)
        tr, va, te = _build_texts(df, splits, prep)
        word = build_word_tfidf(
            tr,
            va,
            te,
            max_features=int(feats.get("word_max_features", 50000)),
            ngram_range=tuple(feats.get("word_ngram_range", [1, 2])),
            min_df=int(feats.get("min_df", 2 if cfg.get("profile") == "smoke" else 3)),
            max_df=0.95,
            sublinear_tf=True,
            dtype="float32",
        )
        from sklearn.linear_model import LogisticRegression

        train_df = subset_by_ids(df, splits["train"])
        val_df = subset_by_ids(df, splits["val"])
        report = {}
        for aspect in ("food", "interior", "service"):
            # Stage 1 detection
            y_det_tr = _labels(train_df, aspect, "detection")
            y_det_va = _labels(val_df, aspect, "detection")
            m1 = ~np.isnan(y_det_tr)
            m1v = ~np.isnan(y_det_va)
            det = LogisticRegression(max_iter=1000, solver="saga", random_state=get_random_state(cfg), n_jobs=1)
            det.fit(word.X_train[m1], y_det_tr[m1].astype(int))
            det_pred = det.predict(word.X_val[m1v])

            # Oracle sentiment on true mentioned
            y_sent_tr = _labels(train_df, aspect, "sentiment")
            y_sent_va = _labels(val_df, aspect, "sentiment")
            ms_tr = ~np.isnan(y_sent_tr)
            ms_va = ~np.isnan(y_sent_va)
            sent = LogisticRegression(max_iter=1000, solver="saga", random_state=get_random_state(cfg), n_jobs=1)
            sent.fit(word.X_train[ms_tr], y_sent_tr[ms_tr].astype(int))
            oracle_pred = sent.predict(word.X_val[ms_va])
            oracle_metrics = compute_sentiment_metrics(y_sent_va[ms_va].astype(int), oracle_pred)

            # Pipeline: only evaluate sentiment where detection predicts 1 AND true sentiment exists
            # Error propagation: among true mentioned (ms_va), which were detected?
            # Align masks on val rows
            det_full = np.zeros(len(val_df), dtype=int)
            det_full[np.where(m1v)[0]] = det_pred
            # Predicted mentioned indices with true sentiment
            pipe_idx = np.where(ms_va & (det_full == 1))[0]
            if len(pipe_idx):
                pipe_pred = sent.predict(word.X_val[pipe_idx])
                pipe_metrics = compute_sentiment_metrics(y_sent_va[pipe_idx].astype(int), pipe_pred)
            else:
                pipe_metrics = None

            missed = int(np.sum(ms_va & (det_full == 0)))
            false_det = int(np.sum((~ms_va) & (det_full == 1) & m1v))
            report[aspect] = {
                "oracle_sentiment_macro_f1": oracle_metrics["macro_f1"],
                "pipeline_sentiment_macro_f1": None if pipe_metrics is None else pipe_metrics["macro_f1"],
                "n_oracle": int(ms_va.sum()),
                "n_pipeline_eval": int(len(pipe_idx)),
                "missed_mentions_by_stage1": missed,
                "false_detections_stage1": false_det,
            }
            print(f"[two-stage] {aspect}: {report[aspect]}")
        (_tables() / "two_stage_pipeline.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        del word, tr, va, te
        release_memory()


def stage_final_smoke_check(cfg: dict[str, Any], ctx: dict[str, Any]) -> None:
    snap = snapshot()
    n_completed = 0
    for path in Path(runtime.get("metrics")).glob("*.json"):
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("status") == "COMPLETED":
                n_completed += 1
        except Exception:
            continue
    summary = {
        "profile": cfg.get("profile"),
        "n_rows": int(len(ctx.get("df", []))),
        "best_prep": ctx.get("best_prep"),
        "resources": snap.to_dict(),
        "artifacts_tables": len(list(Path(_tables()).glob("*.json"))),
        "completed_experiments": n_completed,
        "elapsed_note": "See artifacts/logs/resource_monitor.jsonl for per-stage timings",
    }
    (_tables() / "smoke_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[smoke_check] {summary}")


STAGE_FUNCS = {
    "data_validation": stage_data_validation,
    "eda": stage_eda,
    "baselines": stage_baselines,
    "preprocessing_ablation": stage_preprocessing_ablation,
    "sparse_features": stage_sparse_features,
    "dense_features": stage_dense_features,
    "class_imbalance": stage_class_imbalance,
    "learning_curves": stage_learning_curves,
    "final_evaluation": stage_final_evaluation,
    "error_analysis": stage_error_analysis,
    "two_stage_pipeline": stage_two_stage_pipeline,
    "final_smoke_check": stage_final_smoke_check,
}


def _update_project_status_stage(profile: str, stage: str, status: str, detail: str = "") -> None:
    # Stage log is kept with the run artifacts, not in the repository root.
    path = ROOT / "artifacts" / "runs" / profile / "stage_log.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"\n- [{status}] `{profile}` / `{stage}` {detail}\n"
    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NLP-ABSA experiments locally")
    parser.add_argument("--profile", default="smoke", choices=["smoke", "standard", "research"])
    parser.add_argument("--resume", action="store_true", help="Skip completed experiments")
    parser.add_argument("--stages", nargs="*", help="Optional subset of stages")
    args = parser.parse_args()

    cfg = load_config(args.profile)
    set_thread_env(int(cfg.get("blas_threads", 2)))
    ensure_directories()
    activate_profile(args.profile)
    dirs = profile_dirs(args.profile)
    print(f"profile={args.profile} resume={args.resume}")
    print(f"artifacts={dirs['root']}")
    print(format_snapshot(snapshot()))

    stages = args.stages or cfg.get("stages", [])
    ctx: dict[str, Any] = {}
    t0 = __import__("time").perf_counter()

    # Load prior best prep if resume (profile-scoped)
    best_path = _tables() / "best_preprocessing.json"
    if best_path.exists():
        try:
            ctx["best_prep"] = json.loads(best_path.read_text(encoding="utf-8")).get("best", "P1")
        except Exception:
            ctx["best_prep"] = "P1"

    # If later stages are requested without data_validation, hydrate context.
    needs_data = any(
        s not in {"final_smoke_check"} for s in stages
    ) and "data_validation" not in stages
    if needs_data and "df" not in ctx:
        print("[init] loading data context for partial stage run")
        stage_data_validation(cfg, ctx)

    n_stages = len(stages)
    for i, stage in enumerate(stages, start=1):
        fn = STAGE_FUNCS.get(stage)
        if fn is None:
            print(f"[warn] unknown stage: {stage}")
            continue
        integ = runtime.integrity()
        integ["stage"] = stage
        runtime.set_integrity(integ)
        print(f"\n=== STAGE {i}/{n_stages} {stage} ===")
        print(format_snapshot(snapshot()))
        _update_project_status_stage(args.profile, stage, "RUNNING", f"start={i}/{n_stages}")
        try:
            if stage in {
                "baselines",
                "preprocessing_ablation",
                "sparse_features",
                "dense_features",
                "class_imbalance",
                "learning_curves",
                "final_evaluation",
                "error_analysis",
                "two_stage_pipeline",
            }:
                fn(cfg, ctx, args.resume)
            else:
                fn(cfg, ctx)
            _update_project_status_stage(
                args.profile,
                stage,
                "COMPLETED",
                f"elapsed_total_min={( __import__('time').perf_counter()-t0)/60:.1f}",
            )
        except Exception as exc:
            print(f"[FAILED] stage={stage}: {exc}")
            traceback.print_exc()
            (_tables() / f"stage_{stage}_FAILED.json").write_text(
                json.dumps({"error": repr(exc)}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            _update_project_status_stage(args.profile, stage, "FAILED", repr(exc))
            if stage in {"data_validation"}:
                return 1
            if "df" not in ctx:
                return 1
        release_memory()

    print("\nDone.")
    print(format_snapshot(snapshot()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
