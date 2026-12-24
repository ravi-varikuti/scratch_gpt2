#!/bin/bash
#SBATCH --job-name=train_vlm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

# Train Pure-JAX Robotics VLM (Stage 1 Alignment or Stage 2 Multimodal SFT).
# Usage:
#   # Stage 1 (Projector-only alignment):
#   sbatch slurm/train_vlm.sbatch align /scratch/$USER/robotics_vlm_dataset.jsonl ~/ckpts/flagship_320m_fineweb10b.pkl
#
#   # Stage 2 (Robotics Multimodal SFT):
#   sbatch slurm/train_vlm.sbatch sft /scratch/$USER/robotics_vlm_dataset.jsonl /scratch/$USER/my_llm_ckpts/vlm_stage1/latest.pkl

set -euo pipefail
mkdir -p logs
export PYTHONUNBUFFERED=1
export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$HF_HOME"

STAGE="${1:?Usage: sbatch slurm/train_vlm.sbatch <align|sft> <data.jsonl> <init_ckpt.pkl>}"
DATA_JSONL="${2:?Provide path to robotics_vlm_dataset.jsonl}"
INIT_CKPT="${3:?Provide path to pretrained LLM ckpt (for align) or Stage 1 VLM ckpt (for sft)}"

module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate jax-ai-stack 2>/dev/null || source activate jax-ai-stack

if [[ "$STAGE" == "align" ]]; then
    python -m vlm.train_vlm \
        --config experiments/vlm_stage1_align.yaml \
        --stage align \
        --data_jsonl "$DATA_JSONL" \
        --llm_ckpt "$INIT_CKPT" \
        --ckpt_dir "/scratch/$USER/my_llm_ckpts/vlm_stage1" \
        --batch_size 8 --grad_accum 4 --max_steps 1500 --learning_rate 1e-3
else
    python -m vlm.train_vlm \
        --config experiments/vlm_stage2_sft.yaml \
        --stage sft \
        --data_jsonl "$DATA_JSONL" \
        --vlm_ckpt "$INIT_CKPT" \
        --ckpt_dir "/scratch/$USER/my_llm_ckpts/vlm_stage2" \
        --batch_size 4 --grad_accum 8 --max_steps 2000 --learning_rate 3e-4 --llm_lr_mult 0.25
fi
