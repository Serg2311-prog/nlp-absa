"""Show current experiment status without training."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment_meta import profile_dirs
from src.resource_monitor import format_snapshot, snapshot


def scan(profile: str) -> dict:
    dirs = profile_dirs(profile)
    metrics = dirs["metrics"]
    counts: Counter = Counter()
    rows = []
    for path in sorted(metrics.glob("*.json")):
        if path.name == "registry.jsonl":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            counts["CORRUPT"] += 1
            continue
        st = data.get("status", "UNKNOWN")
        counts[st] += 1
        rows.append(
            {
                "id": data.get("experiment_id"),
                "status": st,
                "stage": data.get("stage") or (data.get("meta") or {}).get("stage"),
                "task": data.get("task"),
                "aspect": data.get("aspect"),
                "score": data.get("primary_score"),
            }
        )
    return {
        "profile": profile,
        "metrics_dir": str(metrics),
        "counts": dict(counts),
        "total": sum(counts.values()),
        "resources": snapshot().to_dict(),
        "recent": rows[-10:],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="standard")
    parser.add_argument("--also-legacy-smoke", action="store_true")
    args = parser.parse_args()
    info = scan(args.profile)
    print(format_snapshot(snapshot()))
    print(json.dumps({k: info[k] for k in ("profile", "metrics_dir", "counts", "total")}, ensure_ascii=False, indent=2))
    if args.also_legacy_smoke:
        legacy = ROOT / "artifacts" / "metrics"
        n = len(list(legacy.glob("*.json")))
        print(f"legacy_smoke_metrics_json_files={n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
