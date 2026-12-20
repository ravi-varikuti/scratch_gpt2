#!/bin/bash
#SBATCH --job-name=gpt_v100_mn
#SBATCH --nodes=2
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:v100:2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
mkdir -p logs

# Activate conda environment on Palmetto
module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack

DATA_DIR="/scratch/$USER/my_llm_data/fineweb_edu"
CKPT_DIR="/scratch/$USER/my_llm_ckpts/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"

# 2 nodes x 2 V100s = 4 GPUs total.
# `srun` launches 1 Python process per node; train.py calls `jax.distributed.initialize()` automatically.
srun python train.py \
    --data_dir "$DATA_DIR" \
    --ckpt_dir "$CKPT_DIR" \
    --dtype float16 \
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
    --run_name "gpt124m_2node_v100"
