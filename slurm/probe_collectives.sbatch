#!/bin/bash
#SBATCH --job-name=jax_comms
#SBATCH --partition=work1
#SBATCH --nodes=2-4
#SBATCH --ntasks=4
#SBATCH --gpus=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-gpu=8G
#SBATCH --constraint="[gpu_type_a100_80gb|gpu_type_h100_80gb|gpu_type_h100_94gb]"
#SBATCH --exclude=nodeau03
#SBATCH --time=00:10:00
#SBATCH --output=jax_comms_%j.out
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
unset PROBE_CPU_TEST
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
export NCCL_DEBUG_FILE="$SLURM_SUBMIT_DIR/nccl_${SLURM_JOB_ID}_%h_%p.log"
host=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
export PROBE_COORDINATOR="$host:$((20000 + SLURM_JOB_ID % 20000))"
echo "Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST, coordinator $PROBE_COORDINATOR"
srun --ntasks=4 --gpus-per-task=1 --kill-on-bad-exit=1 --label python -u slurm/probe_collectives.py
