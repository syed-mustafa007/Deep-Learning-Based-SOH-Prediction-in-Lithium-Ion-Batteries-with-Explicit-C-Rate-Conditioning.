#!/usr/bin/env python3
"""Prepare long-form battery sensor CSV data as 43-channel NPZ sequences."""

from __future__ import annotations

import argparse
from pathlib import Path

from soh_prediction.dataset import dataset_from_csv, save_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Sensor CSV file")
    parser.add_argument("--output", required=True, type=Path, help="Output NPZ file")
    parser.add_argument("--sequence-length", type=int, default=50)
    args = parser.parse_args()

    dataset = dataset_from_csv(args.input, sequence_length=args.sequence_length)
    save_dataset(dataset, args.output)
    print(
        f"Wrote {len(dataset.X)} sequences with shape {dataset.X.shape[1:]} "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
