#!/bin/bash
#SBATCH --job-name=flagship_320m
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h200:2
#SBATCH --mem=32G
#SBATCH --time=14:00:00
#SBATCH --output=logs/%x_%j.out

# Flagship 320M x 10B FineWeb-Edu tokens (BF16 + cuDNN FlashAttention + exact auto-resume)
#
# Default above: 2x H200 (1 node, ~6-9 hrs): micro_batch_size=64 (32/GPU), grad_accum=4
#
# Alternative launch overrides (all keep exact 262,144 tok/step):
#   4x H200 (1 node, ~3-4.5 hrs):
#     sbatch --gres=gpu:h200:4 --time=08:00:00 slurm/train_flagship_320m.sbatch --micro_batch_size 128 --grad_accum_steps 2
#   4x A100 80GB (2 nodes x 2 A100, ~10-14 hrs):
#     sbatch --nodes=2 --ntasks=4 --ntasks-per-node=2 --cpus-per-task=4 --gres=gpu:a100:2 --constraint=gpu_type_a100_80gb --time=18:00:00 slurm/train_flagship_320m.sbatch
#   8x A100 80GB (4 nodes x 2 A100, ~5-7 hrs):
#     sbatch --nodes=4 --ntasks=8 --ntasks-per-node=2 --cpus-per-task=4 --gres=gpu:a100:2 --constraint=gpu_type_a100_80gb --time=10:00:00 slurm/train_flagship_320m.sbatch --micro_batch_size 128 --grad_accum_steps 2

set -euo pipefail
mkdir -p logs
export PYTHONUNBUFFERED=1

module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack

# Fixed checkpoint path so chaining/resuming across jobs picks up automatically!
CKPT_DIR="/scratch/$USER/my_llm_ckpts/flagship_320m_10b"

echo "Flagship 320M | ckpt: $CKPT_DIR | nodes=${SLURM_NNODES:-1} ntasks=${SLURM_NTASKS:-1}"
srun python train.py \
    --config experiments/flagship_320m.yaml \
    --ckpt_dir "$CKPT_DIR" \
    --resume \
    "$@"
