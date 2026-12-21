#!/bin/bash
#SBATCH --job-name=gpt_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:2
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
mkdir -p logs

# Activate conda environment on Palmetto
module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack

DATA_DIR="/scratch/$USER/my_llm_data/fineweb_edu"
CKPT_DIR="/scratch/$USER/my_llm_ckpts/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"

# Same code, just flip `--dtype bfloat16` (A100 native BF16 Tensor Cores, no loss scaling needed)
python train.py \
    --data_dir "$DATA_DIR" \
    --ckpt_dir "$CKPT_DIR" \
    --dtype bfloat16 \
    --n_layers 12 \
    --d_model 768 \
    --hidden_dim 3072 \
    --num_heads 12 \
    --seq_len 512 \
    --micro_batch_size 64 \
    --grad_accum_steps 4 \
    --learning_rate 3e-4 \
    --weight_decay 0.1 \
    --max_steps 20000 \
    --run_name "gpt124m_a100_bf16"
