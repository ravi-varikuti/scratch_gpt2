#!/bin/bash
#SBATCH --job-name=cpu_smoke
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:02:00
#SBATCH --no-requeue
#SBATCH --output=slurm-%j.out

set -euo pipefail
printf 'job=%s host=%s\n' "${SLURM_JOB_ID:?}" "$(hostname)"
python3 -I -S - <<'PY'
total = sum(i*i for i in range(1, 1_000_001))
if total != 333333833333500000:
    raise SystemExit("FAIL: unexpected sum")
print("PASS", total)
PY
