#!/bin/bash
#SBATCH --job-name=gpt_exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:v100:2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

# Usage:
#   sbatch slurm/run_exp.sbatch experiments/a1_lr_1e-3.yaml
#   sbatch slurm/run_exp.sbatch experiments/b5_mini_llama.yaml
#   sbatch --gres=gpu:a100:2 slurm/run_exp.sbatch experiments/b5_mini_llama.yaml --dtype bfloat16

set -euo pipefail
mkdir -p logs
export PYTHONUNBUFFERED=1

CONFIG_PATH="${1:?Usage: sbatch slurm/run_exp.sbatch <experiments/foo.yaml> [extra_cli_args...]}"
shift

# Activate conda environment on Palmetto
module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack

EXP_NAME=$(basename "$CONFIG_PATH" .yaml)
CKPT_DIR="/scratch/$USER/my_llm_ckpts/${EXP_NAME}_${SLURM_JOB_ID}"

echo "Running config: $CONFIG_PATH | ckpt: $CKPT_DIR | nodes=${SLURM_NNODES:-1} ntasks=${SLURM_NTASKS:-1}"
srun python train.py --config "$CONFIG_PATH" --ckpt_dir "$CKPT_DIR" --resume "$@"
