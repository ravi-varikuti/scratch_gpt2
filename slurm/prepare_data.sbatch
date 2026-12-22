#!/bin/bash
#SBATCH --job-name=prep_fineweb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
mkdir -p logs

# Keep HuggingFace cache off /home (small quota on HPC clusters)
export HF_HOME="/scratch/$USER/hf_cache"
mkdir -p "$HF_HOME"

# Activate conda environment (override CONDA_ENV if needed)
module load anaconda3 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack

OUT_DIR="/scratch/$USER/my_llm_data/fineweb_edu"
python prepare_data.py \
    --dataset fineweb_edu \
    --out_dir "$OUT_DIR" \
    --shard_size 100000000 \
    --max_tokens 0 \
    --num_threads "${SLURM_CPUS_PER_TASK:-16}"
