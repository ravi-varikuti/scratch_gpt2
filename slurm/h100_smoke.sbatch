#!/bin/bash
#SBATCH --job-name=h100_smoke
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gpus=h100:1
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out

set -eo pipefail
echo "job=$SLURM_JOB_ID host=$(hostname)"
nvidia-smi
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
python -I - <<'PY'
import statistics, time
import jax
import jax.numpy as jnp

gpu, = jax.local_devices(backend="gpu")
print("JAX", jax.__version__, gpu.device_kind)
if "H100" not in gpu.device_kind:
    raise RuntimeError("Expected an H100")
n = 4096
for dtype, precision in [(jnp.float32, "highest"), (jnp.bfloat16, "default")]:
    a = jax.device_put(jnp.ones((n, n), dtype), gpu)
    mm = jax.jit(lambda x, y: jnp.matmul(x, y, precision=precision))
    for _ in range(5):
        mm(a, a).block_until_ready()
    samples = []
    for _ in range(30):
        start = time.perf_counter()
        out = mm(a, a).block_until_ready()
        samples.append(time.perf_counter() - start)
    if not bool(jnp.all(out == n)):
        raise RuntimeError("Incorrect result")
    t = statistics.median(samples)
    print(f"{a.dtype} {n}x{n}: {t*1000:.3f} ms, {2*n**3/t/1e12:.2f} TFLOP/s")
print("PASS")
PY
