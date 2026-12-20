#!/bin/bash
#SBATCH --job-name=gpt_v100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:v100:2
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
mkdir -p logs

# Activate conda environment on Palmetto
module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack

# Optional: avoid XLA pre-allocating 90% VRAM if debugging
# export XLA_PYTHON_CLIENT_PREALLOCATE=false

DATA_DIR="/scratch/$USER/my_llm_data/fineweb_edu"
CKPT_DIR="/scratch/$USER/my_llm_ckpts/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"

# Global batch = micro_batch_size (32 across 2 GPUs = 16/GPU) * grad_accum (4) * seq_len (512) = 65,536 tokens/step
python train.py \
    --data_dir "$DATA_DIR" \
    --ckpt_dir "$CKPT_DIR" \
    --dtype float16 \
    --n_layers 8 \
    --d_model 512 \
    --hidden_dim 2048 \
    --num_heads 8 \
    --seq_len 512 \
    --micro_batch_size 32 \
    --grad_accum_steps 4 \
    --learning_rate 3e-4 \
    --weight_decay 0.1 \
    --max_steps 15000 \
    --run_name "baseline_v100_fp16"
