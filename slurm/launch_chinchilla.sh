#!/bin/bash
# Launches Round 3: 12-run Chinchilla IsoFLOP Scaling Suite (3 FLOP budgets x 4 model sizes)
#
# All 12 runs use the EXACT same global batch size (65,536 tokens/step) and full cosine decay:
#   - 2x V100 runs: micro_batch_size=32 (16/GPU), grad_accum_steps=4
#   - 4x V100 runs: micro_batch_size=64 (16/GPU), grad_accum_steps=2 (2x faster wall-clock!)
#   - Heavy remat models on 4x V100: micro_batch_size=32 (8/GPU), grad_accum_steps=4
#
# Usage (on Palmetto):
#   bash slurm/launch_chinchilla.sh

set -euo pipefail

submit() {
  local name="$1"
  local gpus="$2"
  local walltime="$3"
  local cfg="$4"
  local steps="$5"
  local mbs="$6"
  local accum="$7"
  local warmup="$8"
  local grp="$9"

  echo "Submitting $name | ${gpus}x V100 | steps=$steps | mbs=$mbs accum=$accum | group=$grp"
  sbatch \
    --job-name="$name" \
    --gres="gpu:v100:${gpus}" \
    --time="$walltime" \
    slurm/run_exp.sbatch "$cfg" \
    --run_name "$name" \
    --group "$grp" \
    --max_steps "$steps" \
    --warmup_steps "$warmup" \
    --micro_batch_size "$mbs" \
    --grad_accum_steps "$accum"
}

# -----------------------
# Budget C1 = 3e16 FLOPs (2x V100, ~20-60 min each)
# -----------------------
submit "c1_n11m" 2 "02:00:00" experiments/scaling/n11m.yaml  7200 32 4 150 "isoflop_c1_3e16"
submit "c1_n25m" 2 "02:00:00" experiments/scaling/n25m.yaml  2950 32 4 100 "isoflop_c1_3e16"
submit "c1_n50m" 2 "02:00:00" experiments/scaling/n50m.yaml  1550 32 4  75 "isoflop_c1_3e16"
submit "c1_n85m" 2 "02:00:00" experiments/scaling/n85m.yaml   900 16 8  50 "isoflop_c1_3e16"

# -----------------------
# Budget C2 = 1e17 FLOPs (4x V100 for long n11m, 2x V100 for rest; ~1-2 hrs each)
# -----------------------
submit "c2_n11m" 4 "04:00:00" experiments/scaling/n11m.yaml 23950 64 2 200 "isoflop_c2_1e17"
submit "c2_n25m" 2 "04:00:00" experiments/scaling/n25m.yaml  9900 32 4 200 "isoflop_c2_1e17"
submit "c2_n50m" 2 "04:00:00" experiments/scaling/n50m.yaml  5150 32 4 150 "isoflop_c2_1e17"
submit "c2_n85m" 2 "04:00:00" experiments/scaling/n85m.yaml  3000 16 8 100 "isoflop_c2_1e17"

# -----------------------
# Budget C3 = 3e17 FLOPs (4x V100 for all 4 runs -> ~1.5-3.5 hrs each!)
# -----------------------
submit "c3_n25m"  4 "06:00:00" experiments/scaling/n25m.yaml  29700 64 2 200 "isoflop_c3_3e17"
submit "c3_n50m"  4 "06:00:00" experiments/scaling/n50m.yaml  15400 64 2 200 "isoflop_c3_3e17"
submit "c3_n85m"  4 "06:00:00" experiments/scaling/n85m.yaml   9000 32 4 200 "isoflop_c3_3e17"
submit "c3_n134m" 4 "06:00:00" experiments/scaling/n134m.yaml  5700 32 4 150 "isoflop_c3_3e17"

echo "All 12 Chinchilla IsoFLOP jobs submitted! Check: squeue -u \$USER"
