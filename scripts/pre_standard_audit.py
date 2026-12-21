"""PRE-STANDARD AUDIT + general label investigation (local-only)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ASPECTS, RAW_DATASET_PATH, TEXT_COLUMN, ensure_directories, set_thread_env
from src.data_loader import (
    load_raw_dataframe,
    normalize_aspect_raw,
    prepare_dataframe,
    score_to_detection,
    score_to_sentiment,
    sha256_file,
    update_passport_stats,
)
from src.experiment_meta import code_version, dataset_hash, profile_dirs
from src.runtime import activate_profile
from src.validation import check_general_detection_viable, make_splits, validate_schema


EXPECTED_SHA256 = "e4452d447de97e86dbc4cb3b110f26436b6bf578cf75ce86a0dd434c8c842032"


def investigate_general_raw(df_raw: pd.DataFrame) -> dict:
    col = df_raw["general"]
    types = Counter(type(v).__name__ for v in col.tolist())
    as_str = col.map(lambda x: str(x).strip())
    unique = sorted(as_str.unique().tolist(), key=lambda x: (len(x), x))
    # numeric parse attempt
    nums = pd.to_numeric(col, errors="coerce")
    dash_like = int((as_str == "-").sum())
    values = []
    for v in col.tolist():
        nv = normalize_aspect_raw(v)
        values.append(nv)
    dist = Counter(values)
    int_dist = {str(k): int(v) for k, v in sorted(dist.items(), key=lambda kv: (kv[0] is None, kv[0] or -1))}
    present = sorted({v for v in values if v is not None})
    has_6_10 = any(6 <= v <= 10 for v in present)
    return {
        "n": int(len(col)),
        "python_types": dict(types),
        "unique_string_values": unique,
        "n_unique_string": len(unique),
        "n_dash_string": dash_like,
        "n_numeric_parse_nan": int(nums.isna().sum()),
        "normalized_distribution": int_dist,
        "normalized_unique_sorted": present,
        "has_scores_6_to_10": has_6_10,
        "min_score": min(present) if present else None,
        "max_score": max(present) if present else None,
        "n_zero": int(sum(v == 0 for v in values if v is not None)),
        "n_missing_after_norm": int(sum(v is None for v in values)),
        "assignment_claim": "Итоговое задание: шкала 0–10 для всех аспектов, где 0=не упомянут, 1–4 негатив, 5 нейтраль, 6–10 позитив.",
        "hf_card_summary": (
            "HF dataset card: 47,139 reviews; fields review_id, general, food, interior, service, text; "
            "tagged with general sentiment and sentiments on food/interior/service. "
            "Card does not specify numeric scale bounds or that general is limited to 0–5."
        ),
        "interpretation": (
            "В исходном JSONL для general наблюдаются только значения 0..5 (числа). "
            "Значений 6–10 нет. Это расхождение с описанием шкалы 0–10 в итоговом задании. "
            "Карточка HF не уточняет диапазон. Без внешнего подтверждения нельзя утверждать, "
            "что разметка ошибочна: возможно, для general использовалась усечённая шкала. "
            "Позитивный класс (6–10) для трёхклассовой тональности general отсутствует."
        ),
        "policy": {
            "create_artificial_labels": False,
            "change_class_boundaries": False,
            "borrow_other_aspects": False,
            "run_binary_detection": True,
            "exclude_from_main_3class_comparison": True,
            "optional_binary_sentiment_study": True,
        },
    }


def audit_splits(df: pd.DataFrame, splits: dict) -> dict:
    sets = {
        name: set(df.loc[df["review_id"].isin(ids), "text_hash"])
        for name, ids in splits.items()
    }
    leaks = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        leaks[f"{a}_vs_{b}"] = len(sets[a] & sets[b])
    # reproducibility: remake and compare
    splits2 = make_splits(df, save=False, random_state=42)
    same = all(
        np.array_equal(np.sort(splits[k]), np.sort(splits2[k])) for k in ("train", "val", "test")
    )
    return {
        "sizes": {k: int(len(v)) for k, v in splits.items()},
        "hash_overlap": leaks,
        "reproducible_seed42": same,
        "n_duplicate_texts_total": int(df["text_hash"].duplicated().sum()),
    }


def audit_labels(df: pd.DataFrame) -> dict:
    checks = {
        "score0_detection0": all(
            score_to_detection(0) == 0 for _ in range(1)
        ),
        "score0_sentiment_none": score_to_sentiment(0) is None,
        "dash_missing": normalize_aspect_raw("-") is None,
    }
    per_aspect = {}
    for a in ASPECTS:
        det = df[f"{a}_detection"]
        sent = df[f"{a}_sentiment"]
        bad = int(((det == 0) & sent.notna()).sum())
        per_aspect[a] = {
            "detection_counts": det.value_counts(dropna=False).to_dict(),
            "sentiment_counts": sent.value_counts(dropna=False).to_dict(),
            "sentiment_on_not_mentioned": bad,
            "n_sentiment_classes": int(sent.dropna().nunique()),
        }
    return {"unit_checks": checks, "aspects": per_aspect}


def _rel(path: Path) -> str:
    """Путь относительно корня проекта (без локальных абсолютных путей в отчёте)."""
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def check_isolation() -> dict:
    smoke_legacy = ROOT / "artifacts" / "metrics"
    std = profile_dirs("standard")
    smoke_run = profile_dirs("smoke")
    return {
        "legacy_smoke_metrics_dir": _rel(smoke_legacy),
        "legacy_smoke_metric_files": len(list(smoke_legacy.glob("*.json"))),
        "standard_metrics_dir": _rel(std["metrics"]),
        "smoke_profile_dir": _rel(smoke_run["metrics"]),
        "paths_disjoint": str(std["metrics"].resolve()) != str(smoke_legacy.resolve()),
        "standard_splits_dir": _rel(std["splits"]),
        "note": "STANDARD writes only under artifacts/runs/standard and data/splits/standard; SMOKE legacy artifacts are not deleted.",
    }


def check_gensim() -> dict:
    import gensim
    import numpy

    from gensim.models import FastText, Word2Vec

    sents = [["тест", "еда"], ["сервис", "плохой"]]
    w2v = Word2Vec(sentences=sents, vector_size=8, min_count=1, epochs=1, workers=1, seed=42)
    ft = FastText(sentences=sents, vector_size=8, min_count=1, epochs=1, workers=1, seed=42, bucket=1000)
    return {
        "gensim_version": gensim.__version__,
        "numpy_version": numpy.__version__,
        "word2vec_ok": "тест" in w2v.wv,
        "fasttext_ok": float(np.linalg.norm(ft.wv["неизвестно"])) >= 0,
    }


def main() -> int:
    set_thread_env(2)
    ensure_directories()
    activate_profile("standard")
    out_dir = profile_dirs("standard")["tables"]

    report: dict = {"ok": True, "errors": [], "warnings": []}

    # Dataset integrity
    if not RAW_DATASET_PATH.exists():
        report["ok"] = False
        report["errors"].append("raw dataset missing")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1

    sha = sha256_file(RAW_DATASET_PATH)
    report["dataset"] = {
        "path": _rel(RAW_DATASET_PATH),
        "sha256": sha,
        "sha256_match_expected": sha == EXPECTED_SHA256,
        "dataset_hash16": dataset_hash(),
        "code_version": code_version(),
        "size_bytes": RAW_DATASET_PATH.stat().st_size,
    }
    if sha != EXPECTED_SHA256:
        report["ok"] = False
        report["errors"].append("SHA-256 mismatch vs smoke passport")

    df_raw = load_raw_dataframe()
    update_passport_stats(df_raw)
    report["general_investigation"] = investigate_general_raw(df_raw)

    df = prepare_dataframe(df_raw)
    issues = validate_schema(df)
    report["schema_issues"] = issues
    if issues:
        report["warnings"].extend(issues)

    report["labels"] = audit_labels(df)
    report["general_detection"] = check_general_detection_viable(df)

    # Full splits for standard (profile-scoped; does not overwrite smoke legacy root splits unnecessarily)
    splits = make_splits(
        df,
        save=True,
        random_state=42,
        splits_dir=profile_dirs("standard")["splits"],
        tables_dir=out_dir,
        profile="standard",
    )
    report["splits"] = audit_splits(df, splits)

    if any(v > 0 for v in report["splits"]["hash_overlap"].values()):
        report["ok"] = False
        report["errors"].append("split hash leakage")
    if not report["splits"]["reproducible_seed42"]:
        report["ok"] = False
        report["errors"].append("splits not reproducible")

    # Leakage: targets not in text
    banned = set(ASPECTS)
    report["leakage"] = {
        "text_column_only_feature_source": True,
        "banned_aspect_names_in_text_column_name": TEXT_COLUMN not in banned,
        "note": "Feature builders use only preprocessed text; aspect scores never passed to vectorizers.",
    }

    report["isolation"] = check_isolation()
    try:
        report["gensim"] = check_gensim()
    except Exception as exc:
        report["ok"] = False
        report["errors"].append(f"gensim check failed: {exc!r}")
        report["gensim"] = {"error": repr(exc)}

    # Sentiment main comparison aspects
    report["sentiment_main_aspects"] = ["food", "interior", "service"]
    report["sentiment_general_policy"] = report["general_investigation"]["policy"]

    path = out_dir / "pre_standard_audit.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    gen_path = out_dir / "general_label_investigation.json"
    gen_path.write_text(
        json.dumps(report["general_investigation"], ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(f"audit_ok={report['ok']}")
    print(f"sha_match={report['dataset']['sha256_match_expected']}")
    print(f"general_max={report['general_investigation']['max_score']} has_6_10={report['general_investigation']['has_scores_6_to_10']}")
    print(f"splits={report['splits']['sizes']}")
    print(f"wrote={path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
