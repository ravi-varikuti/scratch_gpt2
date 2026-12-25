#!/bin/bash
# Run from the repo root. Queue behind an active training job or evaluate a completed one.
set -euo pipefail
train_id="${1:?Usage: bash slurm/submit_llava_eval.sh TRAIN_JOB_ID [best|latest]}"
which_ckpt="${2:-best}"
[[ "$train_id" =~ ^[0-9]+$ && "$which_ckpt" =~ ^(best|latest)$ ]] || exit 2
ckpt="/scratch/$USER/my_llm_ckpts/llava_epoch_$train_id/$which_ckpt.pkl"
mkdir -p logs
ids=$(squeue -h -u "$USER" -o '%A')
deps=()
if grep -Fxq "$train_id" <<< "$ids"; then
    deps=("--dependency=afterok:$train_id" --kill-on-invalid-dep=yes)
    echo "Waiting for successful training job $train_id"
elif [[ ! -s "$ckpt" ]]; then
    echo "No active job or checkpoint $ckpt" >&2
    exit 1
fi
job=$(sbatch --parsable "${deps[@]}" slurm/llava_eval.sbatch "$ckpt")
job=${job%%;*}
echo "Submitted evaluation $job"
echo "Log: logs/llava_eval_$job.out"
echo "Results: logs/llava_eval_$job/"
