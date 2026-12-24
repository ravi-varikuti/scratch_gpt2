#!/bin/bash
#SBATCH --job-name=synth_robotics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out

# Parallel NVIDIA Nemotron synthetic robotics data generator (supports Slurm job arrays!).
# Each array task writes its own disjoint shard so multiple A100 80GB jobs can run in
# parallel whenever GPUs free up, with zero duplicate prompts or file collisions.
#
# Usage:
#   # Single job (50k samples total per mode):
#   sbatch slurm/synth_robotics.sbatch
#
#   # 8 parallel A100 80GB jobs generating 200k embodied + 200k textbook samples total:
#   sbatch --array=0-7 slurm/synth_robotics.sbatch nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 200000 8
#
#   # Or 4 parallel L40 48GB jobs with FP8 (~30 GB, native Ada FP8 Tensor Cores!):
#   sbatch --array=0-3 --gres=gpu:l40:1 --constraint="" slurm/synth_robotics.sbatch nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 100000 4

set -euo pipefail
mkdir -p logs
export PYTHONUNBUFFERED=1
export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$HF_HOME"

MODEL="${1:-nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16}"
TOTAL_SAMPLES="${2:-100000}"
NUM_SHARDS="${3:-${SLURM_ARRAY_TASK_COUNT:-1}}"
MODE_FILTER="${4:-both}"   # "both", "embodied", or "textbook"
SHARD_ID="${SLURM_ARRAY_TASK_ID:-0}"

OUT_DIR="/scratch/$USER/my_llm_data/synth"
mkdir -p "$OUT_DIR"

module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate vllm-env 2>/dev/null || source activate vllm-env
echo "Using python: $(which python)"

SHARD_TAG=$(printf "%02d" "$SHARD_ID")
echo "Model=$MODEL | Mode=$MODE_FILTER | Shard=$SHARD_ID/$NUM_SHARDS | TotalSamples=$TOTAL_SAMPLES | HF_HOME=$HF_HOME"

# 1. Embodied manipulation & failure-recovery <think> traces
if [[ "$MODE_FILTER" == "both" || "$MODE_FILTER" == "embodied" ]]; then
python -m curation.synth_robotics \
    --mode embodied \
    --backend vllm \
    --model "$MODEL" \
    --num_samples "$TOTAL_SAMPLES" \
    --shard_id "$SHARD_ID" \
    --num_shards "$NUM_SHARDS" \
    --out_path "$OUT_DIR/embodied_shard_${SHARD_TAG}.jsonl"
fi

# 2. Robotics kinematics/dynamics/control textbook explanations & Q&A
if [[ "$MODE_FILTER" == "both" || "$MODE_FILTER" == "textbook" ]]; then
python -m curation.synth_robotics \
    --mode textbook \
    --backend vllm \
    --model "$MODEL" \
    --num_samples "$TOTAL_SAMPLES" \
    --shard_id "$SHARD_ID" \
    --num_shards "$NUM_SHARDS" \
    --out_path "$OUT_DIR/textbook_shard_${SHARD_TAG}.jsonl"
fi
