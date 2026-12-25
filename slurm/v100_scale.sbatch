#!/bin/bash
#SBATCH --job-name=v100_scale
#SBATCH --partition=work1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=v100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --exclude=nodeau03
#SBATCH --time=00:30:00
# Submit through submit_v100_scale.sh, which sets exact node, GPU and task counts.
set -eo pipefail
export SCALE_DIR="${1:?Use bash slurm/submit_v100_scale.sh}"
[[ "$SLURM_NTASKS" -eq "$SLURM_JOB_NUM_NODES" ]] || exit 2
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
unset PROBE_CPU_TEST
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
export NCCL_DEBUG_FILE="$SCALE_DIR/nccl_${SLURM_JOB_ID}_%h_%p.log"
host=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
export PROBE_COORDINATOR="$host:$((20000 + SLURM_JOB_ID % 20000))"
echo "Job $SLURM_JOB_ID | $((2 * SLURM_NTASKS)) V100s | $SLURM_JOB_NODELIST | $PROBE_COORDINATOR"
srun --label --kill-on-bad-exit=1 --distribution=block:block --ntasks="$SLURM_NTASKS" \
    --ntasks-per-node=1 --gpus-per-task=v100:2 python -u -m slurm.v100_scale
python -m slurm.v100_summary "$SCALE_DIR"
