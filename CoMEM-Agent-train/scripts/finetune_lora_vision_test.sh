#!/bin/bash

# Get the absolute path to CoMEM-Agent-Inference directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFERENCE_DIR="$(cd "$SCRIPT_DIR/../../CoMEM-Agent-Inference" && pwd)"
export INFERENCE_DIR="$INFERENCE_DIR"

# Get the absolute path to CoMEM-Agent-train directory (parent of scripts)
TRAIN_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEEPSPEED_CONFIG="$TRAIN_DIR/scripts/zero3.json"

MODEL_NAME="/mnt/extra_1/sibo/models--Qwen--Qwen2.5-VL-32B-Instruct/snapshots/7cfb30d71a1f4f49a57592323337a4a4727301da"
export PYTHONPATH="$TRAIN_DIR:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=3,4,5,6
export LOCAL_WORLD_SIZE=4
export WANDB_PROJECT=CoMEM-Agent
export HF_HOME="/mnt/extra_1/sibo/hf_cache"
export TRANSFORMERS_CACHE="/mnt/extra_1/sibo/hf_cache"

GLOBAL_BATCH_SIZE=8
BATCH_PER_DEVICE=1
NUM_DEVICES=4
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

# If you want to tune the `embed_token` with LoRA, You need to tune `lm_head` together
# You should freeze the merger also, because the merger is included in the vision_tower.

cd "$TRAIN_DIR"
deepspeed --master_port 2048 src_agent/training/train.py \
    --use_liger False \
    --lora_enable True \
    --vision_lora True \
    --use_dora False \
    --lora_namespan_exclude "['lm_head', 'embed_tokens']" \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --num_lora_modules -1 \
    --deepspeed "$DEEPSPEED_CONFIG" \
    --model_id $MODEL_NAME \
    --data_path /mnt/extra_1/wenyi/training_data \
    --mds_data_paths "/mnt/extra_1/sibo/mds_training_data/mind2web_augmented,/mnt/extra_1/sibo/mds_training_data/webvoyager" \
    --image_folder '' \
    --remove_unused_columns False \
    --freeze_vision_tower True \
    --freeze_llm True \
    --tune_merger False \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 False \
    --output_dir /mnt/extra_1/sibo/checkpoints/lora_qformer_qwen2_5_vl_32b_32tokens_mind2web_augmented_webvoyager \
    --num_train_epochs 1 \
    --per_device_train_batch_size $BATCH_PER_DEVICE \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --image_min_pixels $((256 * 28 * 28)) \
    --image_max_pixels $((1280 * 28 * 28)) \
    --learning_rate 5e-5 \
    --weight_decay 0.1 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing True \
    --lazy_preprocess True \
    --save_strategy "steps" \
    --save_steps 800 \
    --save_total_limit 10 \
    --dataloader_num_workers 4 \
    --max_grad_norm 3.0 \
    --report_to wandb \
    --run_name lora_qformer_qwen2_5_vl_32b_32tokens_mind2web_augmented_webvoyager