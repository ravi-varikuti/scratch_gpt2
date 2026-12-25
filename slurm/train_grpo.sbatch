#!/bin/bash
#SBATCH --job-name=vlm_grpo
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

# Phase 4: Synchronous Robotics-Native Verifiable RL (GRPO) on 1x H100 (or 1x A100 80GB).
# Zero weight-sync overhead: 413M VLM + frozen BF16 ref + 64 parallel KV-cached rollouts fit in <15 GB!
#
# Usage:
#   sbatch slurm/train_grpo.sbatch /scratch/$USER/my_llm_ckpts/vlm_sft_XXXX/best.pkl grpo_320m_v1
#   sbatch --gres=gpu:a100:1 --constraint=gpu_type_a100_80gb slurm/train_grpo.sbatch <SFT_BEST_PKL> grpo_320m_a100

set -eo pipefail
mkdir -p logs
module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate jax-ai-stack 2>/dev/null || source activate jax-ai-stack

export HF_HOME="/scratch/$USER/hf_cache"
export TIKTOKEN_CACHE_DIR="$HF_HOME/tiktoken"
export PYTHONUNBUFFERED=1

SFT_CKPT="${1:?Usage: sbatch slurm/train_grpo.sbatch <sft_best.pkl> [run_name]}"
RUN_NAME="${2:-grpo_320m_${SLURM_JOB_ID}}"
SFT_DIR="/scratch/$USER/my_llm_data/vlm_sft_v1/prepared"
CKPT_DIR="/scratch/$USER/my_llm_ckpts/${RUN_NAME}"

echo "Phase 4 GRPO | init=$SFT_CKPT | data=$SFT_DIR | ckpt=$CKPT_DIR"
python -m vlm.grpo \
    --vlm_ckpt "$SFT_CKPT" \
    --sft_dir "$SFT_DIR" \
    --ckpt_dir "$CKPT_DIR" \
    --batch_size 10 \
    --group_size 8 \
    --max_prompt_len 160 \
    --max_new_tokens 64 \
    --temperature 0.8 \
    --beta_kl 0.06 \
    --learning_rate 2e-6 \
    --llm_lr_mult 0.5 \
    --max_steps 1000 \
    --warmup_steps 50 \
    --log_every 10 \
    --save_every 100 \
    --run_name "$RUN_NAME"
