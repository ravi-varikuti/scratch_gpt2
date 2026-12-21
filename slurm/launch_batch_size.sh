#!/bin/bash
# Round 4: Critical Batch Size Sweep (32k -> 512k tokens/step) at fixed 655M tokens
#
# Uses 1x A100 80GB (bfloat16) per run so jobs slot straight into `mix` A100 nodes (~40-55 min each).
# Scales LR by sqrt(B) from our proven 64k @ lr=4e-3 anchor, plus 2 lower-LR safety checks at 256k/512k.
#
# Usage (on Palmetto):
#   bash slurm/launch_batch_size.sh

set -euo pipefail

CFG="experiments/batch_size/base_bs.yaml"

submit() {
  local name="$1"
  local mbs="$2"
  local accum="$3"
  local steps="$4"
  local warmup="$5"
  local lr="$6"
  local val_every="$7"

  echo "Submitting $name | tok/step=$((mbs * accum * 512)) | steps=$steps | warmup=$warmup | lr=$lr"
  sbatch \
    --job-name="$name" \
    --gres="gpu:a100:1" \
    --constraint="gpu_type_a100_80gb" \
    --cpus-per-task=6 \
    --mem=16G \
    --time="02:00:00" \
    slurm/run_exp.sbatch "$CFG" \
    --run_name "$name" \
    --micro_batch_size "$mbs" \
    --grad_accum_steps "$accum" \
    --max_steps "$steps" \
    --warmup_steps "$warmup" \
    --learning_rate "$lr" \
    --val_every "$val_every"
}

# Fixed 655,360,000 tokens per run (with ~13M token warmup across all batch sizes)
submit "bs_32k_lr2.8e-3"   64  1 20000 400 2.8e-3 500
submit "bs_64k_lr4.0e-3"   64  2 10000 200 4.0e-3 250
submit "bs_128k_lr5.6e-3"  64  4  5000 100 5.6e-3 125
submit "bs_256k_lr8.0e-3"  64  8  2500  50 8.0e-3  60
submit "bs_512k_lr1.1e-2"  64 16  1250  25 1.1e-2  30

# Safety LR checks at large batch (in case sqrt(B) overshoots stability ceiling)
submit "bs_256k_lr5.6e-3"  64  8  2500  50 5.6e-3  60
submit "bs_512k_lr6.0e-3"  64 16  1250  25 6.0e-3  30

echo "All 7 Critical Batch Size jobs submitted! Check: squeue -u \$USER"
