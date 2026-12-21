"""Project integrity checks for local reproducibility."""

from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    ASPECTS,
    METRICS_DIR,
    PROJECT_ROOT,
    RAW_DATASET_PATH,
    SPLITS_DIR,
    TABLES_DIR,
    ensure_directories,
    set_thread_env,
)
from src.data_loader import (
    load_raw_dataframe,
    normalize_aspect_raw,
    prepare_dataframe,
    score_to_detection,
    score_to_sentiment,
)
from src.preprocessing import PREPROCESSORS, preprocess_p3
from src.validation import load_splits, validate_schema


def check(name: str, cond: bool, detail: str = "") -> bool:
    status = "OK" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    return cond


def main() -> int:
    set_thread_env(2)
    ensure_directories()
    ok = True

    ok &= check("project_root", PROJECT_ROOT.exists())
    ok &= check("raw_dataset", RAW_DATASET_PATH.exists(), str(RAW_DATASET_PATH))

    if RAW_DATASET_PATH.exists():
        df = prepare_dataframe(load_raw_dataframe())
        issues = validate_schema(df)
        ok &= check("schema_issues_empty", not issues, f"issues={issues}")

        # Label mapping unit checks
        ok &= check("score0_detection0", score_to_detection(0) == 0)
        ok &= check("score5_detection1", score_to_detection(5) == 1)
        ok &= check("score0_sentiment_none", score_to_sentiment(0) is None)
        ok &= check("score3_sentiment_neg", score_to_sentiment(3) == 0)
        ok &= check("score5_sentiment_neu", score_to_sentiment(5) == 1)
        ok &= check("score9_sentiment_pos", score_to_sentiment(9) == 2)
        ok &= check("dash_is_missing", normalize_aspect_raw("-") is None)

        # Negation preserved in P3
        t = preprocess_p3("Еда не вкусная и без соли")
        ok &= check("negation_preserved_p3", "не" in t.split() or "без" in t.split(), t)

        for name in PREPROCESSORS:
            out = PREPROCESSORS[name]("Тест URL http://example.com и текст!")
            ok &= check(f"preprocess_{name}_nonempty", len(out) > 0)

    if (SPLITS_DIR / "train_ids.npy").exists():
        splits = load_splits()
        sizes = {k: len(v) for k, v in splits.items()}
        ok &= check("splits_nonempty", all(v > 0 for v in sizes.values()), str(sizes))
    else:
        print("[WARN] splits not found — run experiments first")

    passport = TABLES_DIR / "dataset_passport.json"
    if passport.exists():
        meta = json.loads(passport.read_text(encoding="utf-8"))
        with RAW_DATASET_PATH.open("rb") as f:
            actual_sha = hashlib.file_digest(f, "sha256").hexdigest()
        ok &= check(
            "passport_sha256",
            str(meta.get("sha256", "")).lower() == actual_sha,
            actual_sha,
        )
        ok &= check("passport_n_records", meta.get("n_records") is not None, str(meta.get("n_records")))

    metric_files = set(METRICS_DIR.glob("*.json"))
    metric_files.update(
        (PROJECT_ROOT / "artifacts" / "runs").glob("*/metrics/*.json")
    )
    n_metrics = len(metric_files)
    print(f"[INFO] completed metric files: {n_metrics}")

    required_docs = [
        "README.md",
        "REQUIREMENTS_MATRIX.md",
        "EXPERIMENTS.md",
        "requirements.txt",
    ]
    for doc in required_docs:
        ok &= check(f"doc_{doc}", (PROJECT_ROOT / doc).exists())

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
