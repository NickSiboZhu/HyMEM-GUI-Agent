#!/bin/bash
# One-time script to pre-build MDS training data cache.
# After this completes, pass --mds_data_path to the training script to skip
# expensive on-the-fly data preparation (CLIP loading, FAISS indexing, retrieval).
#
# Usage:
#   bash scripts/prepare_mds_data.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
INFERENCE_DIR="$(cd "$TRAIN_DIR/../CoMEM-Agent-Inference" && pwd)"

export PYTHONPATH="$TRAIN_DIR:$INFERENCE_DIR:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=2

cd "$TRAIN_DIR"

python scripts/prepare_mds_data.py \
    --trajectory_path /mnt/extra_1/wenyi/training_data \
    --filter_by_dataset mind2web \
    --output_dir /mnt/extra_1/sibo/mds_training_data
