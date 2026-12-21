#!/bin/bash
# Round 5: GQA (kv=2, kv=1) + WSD (80% stable / 20% linear cooldown) on 1x A100 BF16
# Runs cleanly on BOTH 40GB and 80GB A100s (~45-55 min each, 655M tokens = 10,000 steps).
#
# Usage (on Palmetto):
#   bash slurm/launch_round5.sh

set -euo pipefail

CFG="experiments/round5/base_r5.yaml"

submit() {
  local name="$1"
  shift
  echo "Submitting $name | extra args: $*"
  sbatch \
    --job-name="$name" \
    --gres="gpu:a100:1" \
    --cpus-per-task=6 \
    --mem=16G \
    --time="02:00:00" \
    slurm/run_exp.sbatch "$CFG" \
    --run_name "$name" "$@"
}

# 1. GQA (4x smaller KV-cache: 8 query heads, 2 KV heads) + Cosine
submit "r5_gqa_kv2"      --num_kv_heads 2 --lr_schedule cosine

# 2. MQA (8x smaller KV-cache: 8 query heads, 1 KV head) + Cosine
submit "r5_mqa_kv1"      --num_kv_heads 1 --lr_schedule cosine

# 3. MHA + WSD (80% constant peak LR, 20% linear cooldown to 0)
submit "r5_wsd_20pct"    --lr_schedule wsd --wsd_decay_frac 0.2

# 4. Combined 2026 recipe: GQA (kv=2) + WSD (80/20)
submit "r5_gqa_kv2_wsd"  --num_kv_heads 2 --lr_schedule wsd --wsd_decay_frac 0.2

echo "All 4 Round 5 (GQA + WSD) jobs submitted! Check: squeue -u \$USER"
