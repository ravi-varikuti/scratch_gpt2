#!/bin/bash
#SBATCH --job-name=gpu_probe
#SBATCH --partition=work1
#SBATCH --nodes=1-4
#SBATCH --ntasks=4
#SBATCH --gpus=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-gpu=8G
#SBATCH --time=00:05:00
#SBATCH --constraint="[gpu_type_a100_80gb|gpu_type_h100_80gb|gpu_type_h100_94gb]"
#SBATCH --output=gpu_probe_%j.out
set -eo pipefail
echo "Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export XLA_PYTHON_CLIENT_PREALLOCATE=false
srun --label --ntasks=4 --gpus-per-task=1 --kill-on-bad-exit=1 python -c '
import os, socket, jax, jax.numpy as jnp
devices = jax.local_devices(backend="gpu")
assert len(devices) == 1, devices
x = jax.device_put(jnp.ones((512, 512)), devices[0])
assert float((x @ x)[0,0]) == 512
print(socket.gethostname(), os.getenv("CUDA_VISIBLE_DEVICES"), devices[0].device_kind, "PASS")
'
echo "All four GPU tasks passed"
