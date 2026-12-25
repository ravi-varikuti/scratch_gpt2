#!/bin/bash
#SBATCH --job-name=llava_sweep
#SBATCH --partition=work1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export HF_HOME="/scratch/$USER/hf_cache" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TIKTOKEN_CACHE_DIR="$HF_HOME/tiktoken"
ckpt="${1:?Pass the annealed checkpoint}"
test -s "$ckpt" || { echo "Missing checkpoint: $ckpt"; exit 1; }
out="logs/llava_sweep_${SLURM_JOB_ID}"
mkdir "$out"
echo "Results: $out"
# Keep the same 32-image gradient groups for all batch sizes. Only accumulation changes.
for batch in 128 64 256 32 512; do
    for lr in 1e-3 3e-4 2e-3 1e-4 4e-3; do
        prefix="$out/b${batch}_lr${lr}"
        echo "Effective batch $batch, peak LR $lr, log $prefix.log"
        if python -m vlm.train_vlm --stage align --config experiments/vlm_stage1_align.yaml \
            --llava_dir "/scratch/$USER/my_llm_data/llava_pretrain" --llava_limit 50000 \
            --llm_ckpt "$ckpt" --seed 0 --batch_size 32 --grad_accum "$((batch / 32))" \
            --loader_workers 2 --prefetch 2 --max_text_len 128 --learning_rate "$lr" \
            --max_steps "$((32768 / batch))" --warmup_steps "$((2048 / batch))" \
            --fixed_eval --val_every "$((2048 / batch))" --val_batches 12 \
            --benchmark_json "$prefix.json" --no_wandb --log_every 16 >"$prefix.log" 2>&1; then
            grep 'val_loss ' "$prefix.log" | tail -1
        elif grep -q 'FloatingPointError: Nonfinite' "$prefix.log"; then
            echo "Nonfinite trial, skipping $prefix"
        else
            tail -30 "$prefix.log"
            exit 1
        fi
    done
    python -m vlm.sweep_summary "$out"
done
