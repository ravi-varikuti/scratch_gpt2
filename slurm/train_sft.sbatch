#!/bin/bash
#SBATCH --job-name=vlm_sft
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:h100:2
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

# Multi-GPU & Multi-Node Stage-2 Robotics Multimodal SFT (JAX SPMD).
# Works on 1 node (NVLink) OR across multiple nodes (InfiniBand via `srun`).
# Usage:
#   # 2x H100 on 1 node (default, ~1.5-2 hrs for 1 full 540k epoch, B=32):
#   sbatch slurm/train_sft.sbatch ~/ckpts/vlm_stage1_best.pkl --run_name sft_320m_2xh100
#
#   # 2x H100 across ANY 2 nodes (1 GPU per node via InfiniBand):
#   sbatch --nodes=2 --ntasks=2 --ntasks-per-node=1 --gres=gpu:h100:1 \
#       slurm/train_sft.sbatch ~/ckpts/vlm_stage1_best.pkl --run_name sft_320m_2n_h100
#
#   # 4x A100 80GB across ANY 4 nodes (1 GPU per node via InfiniBand):
#   sbatch --nodes=4 --ntasks=4 --ntasks-per-node=1 --gres=gpu:a100:1 --constraint=gpu_type_a100_80gb \
#       slurm/train_sft.sbatch ~/ckpts/vlm_stage1_best.pkl --batch_size 64 --run_name sft_320m_4n_a100

set -eo pipefail
mkdir -p logs
module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate jax-ai-stack 2>/dev/null || source activate jax-ai-stack

export HF_HOME="/scratch/$USER/hf_cache"
export TIKTOKEN_CACHE_DIR="$HF_HOME/tiktoken"
export PYTHONUNBUFFERED=1

STAGE1_CKPT="${1:?Usage: sbatch slurm/train_sft.sbatch <stage1_vlm_ckpt.pkl> [extra_args...]}"
shift
SFT_DIR="/scratch/$USER/my_llm_data/vlm_sft_v1/prepared"
CKPT_DIR="/scratch/$USER/my_llm_ckpts/vlm_sft_${SLURM_JOB_ID}"

echo "Stage-2 SFT | init=$STAGE1_CKPT | data=$SFT_DIR | ckpt=$CKPT_DIR | nodes=${SLURM_NNODES:-1} ntasks=${SLURM_NTASKS:-1}"
srun python -m vlm.train_vlm \
    --config experiments/vlm_stage2_sft.yaml \
    --stage sft \
    --sft_dir "$SFT_DIR" \
    --vlm_ckpt "$STAGE1_CKPT" \
    --ckpt_dir "$CKPT_DIR" \
    --batch_size 32 \
    --grad_accum 1 \
    --max_text_len 256 \
    --one_epoch \
    --learning_rate 3e-4 \
    --llm_lr_mult 0.25 \
    --loader_workers 8 \
    --prefetch 2 \
    --log_every 20 \
    --val_every 500 \
    --val_batches 4 \
    --wandb_group vlm_sft_320m \
    --run_name "sft_320m_${SLURM_JOB_ID}" \
    "$@"
