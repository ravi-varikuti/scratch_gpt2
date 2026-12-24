#!/bin/bash
# Run locally from the repo root. Optional second argument is a remote checkpoint path.
set -euo pipefail
host="${1:?Pass the SSH hostname of your cluster}"
ckpt="${2:-}"
[[ "$ckpt" =~ ^[a-zA-Z0-9_./-]*$ ]] || { echo "Use an absolute path with no spaces"; exit 1; }
opts=()
if [[ -S "$HOME/.ssh/llava-control" ]]; then
    opts=(-S "$HOME/.ssh/llava-control")
fi
# Stream source only to an isolated scratch directory. Never touch the remote git checkout.
tar -cf - config.py model.py optim.py vlm/*.py experiments/{flagship_320m,vlm_stage1_align}.yaml \
    slurm/llava_{download,smoke}.sbatch |
ssh "${opts[@]}" "$host" 'set -eo pipefail
    run=$(mktemp -d "/scratch/$USER/llava_run.XXXXXXXX")
    cd "$run"
    tar -xf -
    mkdir logs
    echo "Cluster run directory: $run"
    download=$(sbatch --parsable slurm/llava_download.sbatch)
    echo "Download job: $download"
    sbatch --dependency="afterok:${download%%;*}" --kill-on-invalid-dep=yes slurm/llava_smoke.sbatch ' "$ckpt"
