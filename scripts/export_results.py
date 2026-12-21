"""Export metrics registry to comparative CSV/JSON tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import METRICS_DIR, TABLES_DIR, ensure_directories, set_thread_env


def load_all_results(metrics_dir=METRICS_DIR) -> list[dict]:
    rows = []
    for path in sorted(metrics_dir.glob("*.json")):
        if path.name.endswith(".tmp"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        metrics = data.get("metrics") or {}
        row = {
            "experiment_id": data.get("experiment_id"),
            "status": data.get("status"),
            "task": data.get("task"),
            "aspect": data.get("aspect"),
            "classifier": data.get("classifier") or data.get("kind"),
            "class_weight": data.get("class_weight"),
            "C": data.get("C"),
            "split": data.get("split"),
            "preprocessing": (data.get("meta") or {}).get("preprocessing"),
            "features": (data.get("meta") or {}).get("features"),
            "n_features": ((data.get("meta") or {}).get("feature_meta") or {}).get("n_features"),
            "primary_score": data.get("primary_score"),
            "macro_f1": metrics.get("macro_f1"),
            "weighted_f1": metrics.get("weighted_f1"),
            "f1_pos": metrics.get("f1_pos"),
            "accuracy": metrics.get("accuracy"),
            "balanced_accuracy": metrics.get("balanced_accuracy"),
            "train_sec": data.get("train_sec"),
            "inference_sec": data.get("inference_sec"),
            "n_train": data.get("n_train"),
            "n_eval": data.get("n_eval"),
            "error": data.get("error"),
        }
        rows.append(row)
    return rows


def main() -> int:
    set_thread_env(2)
    ensure_directories()
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=None, help="Filter by split (val/test)")
    parser.add_argument("--profile", choices=["smoke", "standard", "research"], default="standard")
    args = parser.parse_args()
    base = ROOT / "artifacts" / "runs" / args.profile
    tables = base / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    rows = load_all_results(base / "metrics")
    if args.split:
        rows = [r for r in rows if r.get("split") == args.split]

    df = pd.DataFrame(rows)
    out_csv = tables / "experiments_export.csv"
    out_json = tables / "experiments_export.json"
    df.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact method x metric x time for report
    completed = df[df["status"] == "COMPLETED"].copy() if len(df) else df
    if len(completed):
        compact = completed[
            [
                c
                for c in [
                    "experiment_id",
                    "task",
                    "aspect",
                    "preprocessing",
                    "features",
                    "classifier",
                    "class_weight",
                    "n_features",
                    "f1_pos",
                    "macro_f1",
                    "weighted_f1",
                    "accuracy",
                    "train_sec",
                    "inference_sec",
                    "split",
                    "status",
                ]
                if c in completed.columns
            ]
        ]
        compact.to_csv(tables / "comparison_method_metric_time.csv", index=False)

    print(f"exported_rows={len(rows)}")
    print(f"csv={out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
