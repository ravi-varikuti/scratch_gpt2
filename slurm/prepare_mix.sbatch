#!/bin/bash
#SBATCH --job-name=prepare_mix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

# Build weighted uint16 shards + 4-domain held-out val shards for data curation ablation.
# Automatically picks up all parallel synthetic shards under /scratch/$USER/my_llm_data/synth/*.jsonl
#
# Usage:
#   sbatch slurm/prepare_mix.sbatch control
#   sbatch slurm/prepare_mix.sbatch real_mix
#   sbatch slurm/prepare_mix.sbatch synth_mix

set -euo pipefail
mkdir -p logs
export PYTHONUNBUFFERED=1
export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$HF_HOME"

RECIPE="${1:-real_mix}"
TRAIN_TOKENS="${2:-1000000000}"
BASE_OUT="/scratch/$USER/my_llm_data"
SYNTH_DIR="$BASE_OUT/synth"

module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack

shopt -s nullglob
SYNTH_FILES=("$SYNTH_DIR"/*.jsonl)
EXTRA_ARGS=()
if (( ${#SYNTH_FILES[@]} > 0 )); then
    EXTRA_ARGS+=(--synth_jsonl "${SYNTH_FILES[@]}")
fi

case "$RECIPE" in
    control)   OUT_DIR="$BASE_OUT/mix_control_1b" ;;
    real_mix)  OUT_DIR="$BASE_OUT/mix_real_1b" ;;
    synth_mix) OUT_DIR="$BASE_OUT/mix_synth_1b" ;;
    *) echo "Unknown recipe: $RECIPE (use control | real_mix | synth_mix)"; exit 1 ;;
esac

echo "Preparing recipe=$RECIPE ($TRAIN_TOKENS tokens, ${#SYNTH_FILES[@]} synth shard(s)) -> $OUT_DIR"
python -m curation.prepare_mix \
    --recipe "$RECIPE" \
    --out_dir "$OUT_DIR" \
    --train_tokens "$TRAIN_TOKENS" \
    --val_tokens_per_domain 2000000 \
    "${EXTRA_ARGS[@]}"
