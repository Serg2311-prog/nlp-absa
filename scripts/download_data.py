"""Download and fingerprint the restaurants_reviews dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RAW_DATASET_PATH, ensure_directories, set_thread_env
from src.data_loader import download_dataset, load_raw_dataframe, prepare_dataframe, update_passport_stats


def main() -> int:
    set_thread_env(2)
    ensure_directories()
    parser = argparse.ArgumentParser(description="Download restaurants_reviews.jsonl")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    args = parser.parse_args()

    meta = download_dataset(force=args.force)
    print(f"path={meta['local_path']}")
    print(f"size_bytes={meta['size_bytes']}")
    print(f"sha256={meta['sha256']}")

    df_raw = load_raw_dataframe(RAW_DATASET_PATH)
    df = prepare_dataframe(df_raw)
    stats = update_passport_stats(df_raw)
    print(f"n_records={stats.get('n_records')}")
    print(f"n_unique_texts={stats.get('n_unique_texts')}")
    print(f"columns={stats.get('columns')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
