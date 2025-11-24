#!/bin/bash

# ==============================================================================
# GUI-Agent Runner Script (entry point)
# ==============================================================================
# This script runs evaluations for different benchmarks and models.
# It supports Reasoning Bank (text or multimodal) injection.
#
# Usage:
#   ./run_agent.sh --eval_type <type> --domain <domain> --model <model> [options]
#
# Examples:
#   ./run_agent.sh --eval_type webvoyager --domain Amazon --model qwen2.5-vl \
#     --grounding_model_name ui-ins-7b --grounding_mode force \
#     --use_reasoning_bank --reasoning_bank_multimodal \
#     --reasoning_bank_path memory/reasoning_bank_Amazon.jsonl \
#     --reasoning_index_base memory_index/reasoning_bank_mm --reasoning_top_k 2
# ==============================================================================

# Default values
EVAL_TYPE="mmina"
DOMAIN="shopping"
MODEL="qwen2.5-vl"
GROUNDING_MODEL="ui-ins-7b"  # Default grounding model
TOOL_MODEL=""                # Optional tool LLM override (defaults handled in code)
GROUNDING_MODE="auto"        # auto|prefer|force|off
MAX_STEPS=15
MAX_OBS_LENGTH=8192
RESULT_DIR="results"
USE_MEMORY=false
USE_CONTINUOUS_MEMORY=false
USE_HISTORY=false
COLLECT_TRAINING_DATA=false
SAVE_EXAMPLES_MEMORY=false
USE_REASONING_BANK=false
REASONING_BANK_PATH=""
REASONING_TOP_K=""
REASONING_DOMAIN_FILTER=""
REASONING_INDEX_BASE=""
REASONING_BANK_MULTIMODAL=false
OPEN_ROUTER_API_KEY=""

# Get script directory and project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --eval_type|--evaluation_type)
            EVAL_TYPE="$2"
            shift 2
            ;;
        --domain)
            DOMAIN="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --grounding_model_name|--grounding_model)
            GROUNDING_MODEL="$2"
            shift 2
            ;;
        --tool_model_name|--tool_model)
            TOOL_MODEL="$2"
            shift 2
            ;;
        --grounding_mode)
            GROUNDING_MODE="$2"
            shift 2
            ;;
        --use_memory)
            USE_MEMORY=true
            shift
            ;;
        --use_continuous_memory)
            USE_CONTINUOUS_MEMORY=true
            shift
            ;;
        --use_history)
            # Accept either no value (sets true) or an explicit value
            if [[ -n "$2" && "$2" != --* ]]; then
                USE_HISTORY="$2"
                shift 2
            else
                USE_HISTORY=true
                shift
            fi
            ;;
        --collect_training_data)
            COLLECT_TRAINING_DATA=true
            shift
            ;;
        --save_examples_memory)
            SAVE_EXAMPLES_MEMORY=true
            shift
            ;;
        --use_reasoning_bank)
            USE_REASONING_BANK=true
            shift
            ;;
        --reasoning_bank_path)
            REASONING_BANK_PATH="$2"
            shift 2
            ;;
        --reasoning_top_k)
            REASONING_TOP_K="$2"
            shift 2
            ;;
        --reasoning_domain_filter)
            REASONING_DOMAIN_FILTER="$2"
            shift 2
            ;;
        --reasoning_index_base)
            REASONING_INDEX_BASE="$2"
            shift 2
            ;;
        --reasoning_bank_multimodal)
            REASONING_BANK_MULTIMODAL=true
            shift
            ;;
        --open_router_api_key)
            OPEN_ROUTER_API_KEY="$2"
            shift 2
            ;;
        --max_steps)
            MAX_STEPS="$2"
            shift 2
            ;;
        --result_dir)
            RESULT_DIR="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --eval_type TYPE               Evaluation type (mmina, mind2web, webvoyager)"
            echo "  --domain DOMAIN                Domain for evaluation"
            echo "  --model MODEL                  Model to use for agent (default: qwen2.5-vl)"
            echo "  --grounding_model_name MODEL   Model to use for grounding (default: ui-ins-7b)"
            echo "  --tool_model_name MODEL        Model to use for tool LLM (default: qwen2.5-vl)"
            echo "  --grounding_mode MODE          Grounding usage: auto|prefer|force|off (default: auto)"
            echo "  --max_steps N                  Maximum steps per task (default: 15)"
            echo "  --result_dir DIR               Results directory (default: results)"
            echo "  --use_memory                   Enable experience memory"
            echo "  --use_continuous_memory        Enable continuous memory"
            echo "  --collect_training_data        Collect training data during evaluation"
            echo "  --save_examples_memory         Save trajectory examples for future distillation"
            echo "  --use_history                  Inject step-history reflection each turn"
            echo "  --use_reasoning_bank           Enable reasoning bank retrieval"
            echo "  --reasoning_bank_path PATH     Path to reasoning bank JSONL"
            echo "  --reasoning_top_k N            Number of items to inject (default: 2)"
            echo "  --reasoning_domain_filter BOOL Filter by current domain (default: True)"
            echo "  --reasoning_index_base PATH    Reasoning bank FAISS index base path"
            echo "  --reasoning_bank_multimodal    Use multimodal reasoning bank (text + images)"
            echo "  --open_router_api_key KEY      Override OpenRouter API key for this run"
            echo "  --help, -h                     Show this help message"
            echo ""
            echo "Supported Evaluation Types & Domains:"
            echo "  mmina:       shopping, wikipedia, normal, multi567, compare, multipro"
            echo "  mind2web:    test_website, test_domain_Info, test_domain_Service"
            echo "  webvoyager:  test, Allrecipes, Amazon, Apple, ArXiv, Booking, GitHub,"
            echo "               Google_Map, Google_Search, Google_Flights, ESPN, Huggingface,"
            echo "               BBC_News, Wolfram_Alpha"
            echo ""
            echo "Supported Models:"
            echo "  qwen3-vl, qwen3-vl-or, qwen2.5-vl, qwen2-vl, qwen2.5-vl-32b, ui-tars,"
            echo "  ui-ins-7b, ui-ins-32b, cogagent, websight, gemini, claude, gpt-4o"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Validate evaluation type
case $EVAL_TYPE in
    mmina|mind2web|webvoyager)
        ;;
    *)
        echo "Error: Invalid evaluation type '$EVAL_TYPE'"
        echo "Supported types: mmina, mind2web, webvoyager"
        exit 1
        ;;
esac

# Validate model
case $MODEL in
    qwen3-vl|qwen3-vl-or|qwen2.5-vl|qwen2-vl|qwen2.5-vl-32b|ui-tars|ui-ins-7b|ui-ins-32b|cogagent|gemini|claude|gpt-4o|websight)
        ;;
    *)
        echo "Warning: Model '$MODEL' not in predefined list. Make sure it's configured in llm_config.py"
        ;;
esac

# Set result directory based on eval type, domain, and model
DATETIME=$(date +"%Y%m%d_%H%M%S")
FULL_RESULT_DIR="${RESULT_DIR}/${EVAL_TYPE}/${DOMAIN}/${MODEL}/${DATETIME}"

# Create result directory
mkdir -p "$FULL_RESULT_DIR"

# Build command
CMD="python \"$PROJECT_ROOT/run.py\" \
    --evaluation_type \"$EVAL_TYPE\" \
    --domain \"$DOMAIN\" \
    --model \"$MODEL\" \
    --grounding_model_name \"$GROUNDING_MODEL\" \
    --grounding_mode \"$GROUNDING_MODE\" \
    --max_steps \"$MAX_STEPS\" \
    --result_dir \"$FULL_RESULT_DIR\" \
    --datetime \"$DATETIME\""

# Optional tool model override
if [ -n "$TOOL_MODEL" ]; then
    CMD="$CMD --tool_model_name \"$TOOL_MODEL\""
fi

# Add optional flags
if [ "$USE_MEMORY" = true ]; then
    CMD="$CMD --use_memory True"
fi

if [ "$USE_CONTINUOUS_MEMORY" = true ]; then
    CMD="$CMD --use_continuous_memory True"
fi

if [ "$USE_HISTORY" = true ] || [ "$USE_HISTORY" = "True" ]; then
    CMD="$CMD --use_history True"
fi

if [ "$COLLECT_TRAINING_DATA" = true ]; then
    CMD="$CMD --collect_training_data"
fi

if [ "$SAVE_EXAMPLES_MEMORY" = true ]; then
    CMD="$CMD --save_examples_memory"
fi

# Reasoning bank flags
if [ "$USE_REASONING_BANK" = true ]; then
    CMD="$CMD --use_reasoning_bank True"
fi
if [ -n "$REASONING_BANK_PATH" ]; then
    CMD="$CMD --reasoning_bank_path \"$REASONING_BANK_PATH\""
fi
if [ -n "$REASONING_TOP_K" ]; then
    CMD="$CMD --reasoning_top_k \"$REASONING_TOP_K\""
fi
if [ -n "$REASONING_DOMAIN_FILTER" ]; then
    CMD="$CMD --reasoning_domain_filter \"$REASONING_DOMAIN_FILTER\""
fi
if [ -n "$REASONING_INDEX_BASE" ]; then
    CMD="$CMD --reasoning_index_base \"$REASONING_INDEX_BASE\""
fi
if [ "$REASONING_BANK_MULTIMODAL" = true ]; then
    CMD="$CMD --reasoning_bank_multimodal True"
    # If user didn't specify an index base, use multimodal default
    if [ -z "$REASONING_INDEX_BASE" ]; then
        CMD="$CMD --reasoning_index_base \"memory_index/reasoning_bank_mm\""
    fi
fi

if [ -n "$OPEN_ROUTER_API_KEY" ]; then
    CMD="$CMD --open_router_api_key \"$OPEN_ROUTER_API_KEY\""
fi

# Print configuration
echo "============================================"
echo "GUI-Agent Runner"
echo "============================================"
echo "Evaluation Type: $EVAL_TYPE"
echo "Domain:          $DOMAIN"
echo "Agent Model:     $MODEL"
echo "Grounding Model: $GROUNDING_MODEL"
echo "Tool Model:      ${TOOL_MODEL:-default}"
echo "Grounding Mode:  $GROUNDING_MODE"
echo "Max Steps:       $MAX_STEPS"
echo "Result Dir:      $FULL_RESULT_DIR"
echo "Use Memory:      $USE_MEMORY"
echo "Use Continuous Memory: $USE_CONTINUOUS_MEMORY"
echo "Use History:     $USE_HISTORY"
echo "Use Reasoning Bank:    $USE_REASONING_BANK"
echo "Reasoning Bank MM:     $REASONING_BANK_MULTIMODAL"
echo "============================================"
echo ""
echo "Running command:"
echo "$CMD"
echo ""
echo "============================================"

# Set LD_LIBRARY_PATH to include conda lib directory for Chromium
if [ -n "$CONDA_PREFIX" ]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
    echo "Set LD_LIBRARY_PATH to include conda lib: $CONDA_PREFIX/lib"
fi

# Run the evaluation
eval $CMD

# Check exit status
if [ $? -eq 0 ]; then
    echo ""
    echo "============================================"
    echo "Run completed successfully!"
    echo "Results saved to: $FULL_RESULT_DIR"
    echo "============================================"
else
    echo ""
    echo "============================================"
    echo "Run failed with exit code $?"
    echo "============================================"
    exit 1
fi


