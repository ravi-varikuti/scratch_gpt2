#!/bin/bash
# bash slurm/submit_v100_scale.sh [2 4 8 16 32 64]
# V100_GB=32 selects the 32 GiB pool. PARALLEL=1 removes job dependencies.
set -euo pipefail
cd "$(dirname "$0")/.."
gb=${V100_GB:-16}
[[ "$gb" == 16 || "$gb" == 32 ]] || { echo "V100_GB must be 16 or 32"; exit 2; }
if (( $# == 0 )); then set -- 2 4 8 16 32 64; fi
declare -A seen=()
for n in "$@"; do
    case "$n" in 2|4|8|16|32|64) ;; *) echo "Invalid GPU count: $n"; exit 2;; esac
    [[ -z "${seen[$n]:-}" ]] || { echo "Duplicate GPU count: $n"; exit 2; }
    seen[$n]=1
done
mkdir -p logs
out=$(mktemp -d "$PWD/logs/v100_${gb}gb_XXXXXXXX")
echo "Results: $out"
echo "Summary: python -m slurm.v100_summary '$out'"
dep=()
for n in "$@"; do
    nodes=$((n / 2))
    job=$(sbatch --parsable "${dep[@]}" --nodes="$nodes" --ntasks="$nodes" --gpus="v100:$n" \
        --constraint="gpu_type_v100_${gb}gb" --job-name="v100_${n}g" \
        --output="$out/g${n}_%j.out" slurm/v100_scale.sbatch "$out")
    job=${job%%;*}
    echo "$job $n GPUs $nodes nodes" | tee -a "$out/jobs.txt"
    if [[ ${PARALLEL:-0} != 1 ]]; then dep=("--dependency=afterok:$job" --kill-on-invalid-dep=yes); fi
done
