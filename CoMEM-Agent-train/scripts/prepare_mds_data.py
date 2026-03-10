#!/usr/bin/env python
"""
One-time script: run load_trajectories_onfly and write the results to MDS format.

Usage:
    python scripts/prepare_mds_data.py \
        --trajectory_path /mnt/extra_1/wenyi/training_data/mind2web \
        --filter_by_dataset mind2web \
        --output_dir /mnt/extra_1/sibo/mds_training_data/mind2web
"""

import argparse
import json
import os
import sys
from pathlib import Path
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Make sure CoMEM-Agent-Inference is importable
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_ROOT = REPO_ROOT / "CoMEM-Agent-Inference"
TRAIN_ROOT = REPO_ROOT / "CoMEM-Agent-train"
if not INFERENCE_ROOT.is_dir():
    raise FileNotFoundError(f"Could not find CoMEM-Agent-Inference at: {INFERENCE_ROOT}")
if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))
if str(TRAIN_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAIN_ROOT))

from streaming import MDSWriter
from data_preparation.prepare_training_data_onfly import load_trajectories_onfly

# MDS column schema – must match what load_mds / SupervisedDataset expects
MDS_COLUMNS = {
    "messages": "json",
    "response": "json",
    "task_id": "str",
    "task_description": "str",
    "similar_trajectories": "json",
    "recent_trajectory": "json",
}


def write_records_to_mds(records, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    with MDSWriter(out=output_dir, columns=MDS_COLUMNS, exist_ok=True) as writer:
        for record in tqdm(records, desc="Writing MDS shards"):
            writer.write(
                {
                    "messages": record["messages"],
                    "response": record["response"],
                    "task_id": record["task_id"],
                    "task_description": record["task_description"],
                    "similar_trajectories": record.get("similar_trajectories", []),
                    "recent_trajectory": record.get("recent_trajectory", []),
                }
            )

    print(f"Wrote {len(records)} samples to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Prepare MDS training data cache")
    parser.add_argument(
        "--trajectory_path",
        type=str,
        required=True,
        help="Root path to raw trajectory data (e.g. /mnt/extra_1/wenyi/training_data)",
    )
    parser.add_argument(
        "--filter_by_dataset",
        type=str,
        default=None,
        help="Comma-separated dataset names to include (e.g. 'mind2web')",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/mnt/extra_1/sibo/mds_training_data",
        help="Where to write MDS shards",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional cap on number of samples to process",
    )
    args = parser.parse_args()

    dataset_filter = None
    if args.filter_by_dataset:
        dataset_filter = [s.strip() for s in args.filter_by_dataset.split(",")]

    # Append dataset name to output dir for clarity
    if dataset_filter and len(dataset_filter) == 1:
        output_dir = os.path.join(args.output_dir, dataset_filter[0])
    else:
        output_dir = args.output_dir

    print(f"Loading trajectories from: {args.trajectory_path}")
    print(f"Filter by dataset: {dataset_filter}")
    print(f"Output MDS dir: {output_dir}")

    records = load_trajectories_onfly(
        trajectory_path=args.trajectory_path,
        max_samples=args.max_samples,
        filter_by_dataset=dataset_filter,
    )

    if not records:
        raise ValueError("No records were loaded — nothing to write.")

    print(f"Loaded {len(records)} records. Writing to MDS...")
    write_records_to_mds(records, output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
