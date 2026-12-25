#!/bin/bash
#SBATCH --job-name=vlm_sft
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

# Stage-2 Robotics Multimodal SFT on prepared 540k multi-ZIP dataset.
# Usage:
#   # SFT-A (Frozen SigLIP baseline):
#   sbatch slurm/train_sft.sbatch /path/to/stage1/best.pkl
#
#   # SFT-B (Unfrozen SigLIP ablation - tests robotics visual feature tuning):
#   sbatch slurm/train_sft.sbatch /path/to/stage1/best.pkl --unfreeze_vision --vision_lr_mult 0.05 --run_name sft_320m_unfreeze_vis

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

echo "Stage-2 SFT | init=$STAGE1_CKPT | data=$SFT_DIR | ckpt=$CKPT_DIR"
python -m vlm.train_vlm \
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
    --loader_workers 6 \
    --prefetch 2 \
    --log_every 20 \
    --val_every 500 \
    --val_batches 4 \
    --wandb_group vlm_sft_320m \
    --run_name "sft_320m_${SLURM_JOB_ID}" \
    "$@"
