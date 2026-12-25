#!/bin/bash
#SBATCH --job-name=eval_vlm
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

# Quantitative Robotics VLM Benchmark on held-out SFT val split (2D pointing, IoU, ADE/EPE, 3D QA, <think>).
# Usage:
#   sbatch slurm/eval_vlm.sbatch /scratch/$USER/my_llm_ckpts/vlm_sft_XXXX/best.pkl eval_out/frozen
#   sbatch --gres=gpu:h100:1 --constraint="" slurm/eval_vlm.sbatch /scratch/$USER/my_llm_ckpts/vlm_sft_YYYY/best.pkl eval_out/unfreeze

set -eo pipefail
mkdir -p logs
module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate jax-ai-stack 2>/dev/null || source activate jax-ai-stack

export HF_HOME="/scratch/$USER/hf_cache"
export TIKTOKEN_CACHE_DIR="$HF_HOME/tiktoken"
export PYTHONUNBUFFERED=1

VLM_CKPT="${1:?Usage: sbatch slurm/eval_vlm.sbatch <vlm_ckpt.pkl> [out_dir] [max_per_source]}"
OUT_DIR="${2:-eval_out/run_${SLURM_JOB_ID}}"
MAX_PER="${3:-50}"
SFT_DIR="/scratch/$USER/my_llm_data/vlm_sft_v1/prepared"

echo "Evaluating VLM: $VLM_CKPT -> $OUT_DIR ($MAX_PER per source)"
python -m vlm.generate_vlm \
    --mode eval \
    --vlm_ckpt "$VLM_CKPT" \
    --sft_dir "$SFT_DIR" \
    --max_per_source "$MAX_PER" \
    --out_dir "$OUT_DIR"
