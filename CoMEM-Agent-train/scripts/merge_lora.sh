#!/bin/bash

# Please set the model name according to your needs
# MODEL_NAME="Qwen/Qwen2.5-VL-3B-Instruct"
# MODEL_NAME="Qwen/Qwen2.5-VL-7B-Instruct"
# MODEL_NAME="Qwen/Qwen3-VL-8B-Instruct"
MODEL_NAME="Qwen/Qwen2.5-VL-32B-Instruct"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="$TRAIN_DIR:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=2
export HF_HOME="/mnt/extra_1/sibo"
export HF_HUB_CACHE="/mnt/extra_1/sibo"
export HUGGINGFACE_HUB_CACHE="/mnt/extra_1/sibo"

cd "$TRAIN_DIR"

python src_agent/merge_lora_weights.py \
    --model-path /mnt/extra_1/sibo/checkpoints/lora_qformer_qwen2_5_vl_32b/checkpoint-1098 \
    --model-base $MODEL_NAME  \
    --save-model-path /mnt/extra_1/sibo/checkpoints/lora_qformer_qwen2_5_vl_32b/checkpoint-1098-merged \
    --safe-serialization