#!/bin/bash
#SBATCH --job-name=h100_compare
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h100:8
#SBATCH --constraint=gpu_type_h100_80gb
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:20:00
#SBATCH --output=h100_compare_%j.out
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
out="logs/h100_compare_$SLURM_JOB_ID"
mkdir -p "$out"
args=()
if [[ -n "${1:-}" ]]; then args=(--baseline "$1"); fi
echo "Matched FP16, standard attention, rematerialization | $SLURM_JOB_NODELIST | $out"
srun --ntasks=1 --gpus-per-task=h100:8 python -m slurm.h100_compare "${args[@]}" --out "$out/fp16.json"
echo "H100 BF16, cuDNN attention, no rematerialization"
srun --ntasks=1 --gpus-per-task=h100:8 python -m slurm.h100_compare "${args[@]}" --optimized --out "$out/bf16.json"
