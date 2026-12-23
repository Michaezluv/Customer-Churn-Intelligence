#!/usr/bin/env python3
"""End-to-end: download → SQLite → train."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Churn intelligence pipeline")
    parser.add_argument("--quick", action="store_true", help="Smaller grids for smoke runs")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    from scripts.download_data import download
    from src.database import build_database
    from src.train import train_and_evaluate

    download(force=args.force_download)
    build_database()
    summary = train_and_evaluate(quick=args.quick)
    print("\nPipeline complete. Winner:", summary["winner"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
