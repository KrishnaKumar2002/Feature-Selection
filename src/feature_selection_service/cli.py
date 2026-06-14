from __future__ import annotations

import argparse
import json
from pathlib import Path

from feature_selection_service.services.kaggle_data import download_dataset, load_tabular_file
from feature_selection_service.services.selection import select_features


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Industrial feature selection toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="Download the Kaggle dataset into a local directory")
    download.add_argument("--dataset", default="uciml/aps-failure-at-scania-trucks-data-set")
    download.add_argument("--output-dir", default="data")

    run = subparsers.add_parser("run", help="Run feature selection on a local dataset file")
    run.add_argument("--input", required=True, help="Path to a CSV or TXT file")
    run.add_argument("--target", required=True)
    run.add_argument("--strategy", default="ensemble")
    run.add_argument("--top-k", type=int, default=20)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "download":
        path = download_dataset(args.dataset, args.output_dir)
        print(path)
        return 0

    if args.command == "run":
        frame = load_tabular_file(Path(args.input))
        result = select_features(frame, args.target, args.strategy, args.top_k)
        print(json.dumps(result.__dict__, indent=2, default=str))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

