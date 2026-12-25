#!/bin/bash
#SBATCH --job-name=vlm_sft
#SBATCH --partition=work1
#SBATCH --ntasks=2
#SBATCH --gpus-per-task=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

# Flexible Multi-GPU Stage-2 Robotics Multimodal SFT (JAX SPMD via `srun`).
# Uses `--ntasks` + `--gpus-per-task` with NO fixed `--nodes`, so Slurm automatically
# packs tasks onto 1 node OR spreads across multiple nodes — whichever starts fastest!
#
# Usage:
#   # 2x H100 (1 or 2 nodes, whichever is free first, B=32):
#   sbatch slurm/train_sft.sbatch ~/ckpts/vlm_stage1_best.pkl --run_name sft_320m_2xh100_frozen
#
#   # 4x H100 (1 to 4 nodes, whichever is free first, B=64):
#   sbatch --ntasks=4 slurm/train_sft.sbatch ~/ckpts/vlm_stage1_best.pkl --batch_size 64 --run_name sft_320m_4xh100_frozen
#
#   # 4x A100 80GB (1 to 4 nodes, whichever is free first, B=64):
#   sbatch --ntasks=4 --gpus-per-task=a100:1 --constraint=gpu_type_a100_80gb \
#       slurm/train_sft.sbatch ~/ckpts/vlm_stage1_best.pkl --batch_size 64 --run_name sft_320m_4xa100_frozen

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

echo "Stage-2 SFT | init=$STAGE1_CKPT | data=$SFT_DIR | ckpt=$CKPT_DIR | nodes=${SLURM_NNODES:-1} ntasks=${SLURM_NTASKS:-1} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
CMD=(
    python -m vlm.train_vlm
    --config experiments/vlm_stage2_sft.yaml
    --stage sft
    --sft_dir "$SFT_DIR"
    --vlm_ckpt "$STAGE1_CKPT"
    --ckpt_dir "$CKPT_DIR"
    --batch_size 32
    --grad_accum 1
    --max_text_len 256
    --one_epoch
    --learning_rate 3e-4
    --llm_lr_mult 0.25
    --loader_workers 6
    --prefetch 2
    --log_every 20
    --val_every 500
    --val_batches 4
    --wandb_group vlm_sft_320m
    --run_name "sft_320m_${SLURM_JOB_ID}"
    "$@"
)

if [[ "${SLURM_NNODES:-1}" -eq 1 ]]; then
    # Single node: run 1 process owning all allocated GPUs directly over NVLink
    # (avoids Slurm --gpus-per-task splitting CUDA_VISIBLE_DEVICES across same-node tasks).
    SLURM_NTASKS=1 "${CMD[@]}"
else
    # Multi-node: 1 process per task across InfiniBand via jax.distributed.initialize().
    # --gpu-bind=none exposes all allocated GPUs on each node so mixed topologies (2+2, 2+1+1)
    # keep full intra-node NVLink P2P without 'invalid device ordinal'.
    srun --gpu-bind=none "${CMD[@]}"
fi
