#!/bin/bash
#SBATCH --job-name=llava_bench
#SBATCH --partition=work1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# sbatch slurm/llava_bench.sbatch CHECKPOINT [MICROBATCH_FOR_LR_SWEEP]
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export HF_HOME="/scratch/$USER/hf_cache" HF_HUB_OFFLINE=1
export TIKTOKEN_CACHE_DIR="$HF_HOME/tiktoken"
export PYTHONUNBUFFERED=1
ckpt="${1:?Pass the annealed LLM checkpoint}"
test -s "$ckpt" || { echo "Missing checkpoint $ckpt"; exit 1; }
out=$(mktemp -d "logs/llava_bench_${SLURM_JOB_ID}.XXXXXX")
echo "Results: $out"
nvidia-smi --query-gpu=name,memory.total --format=csv

# Each trial starts from the same checkpoint, seed, image order and fresh GPU allocator.
trial() {
    local micro=$1 lr=$2 steps=$3 warm=$4 val=$5
    local prefix="$out/m${micro}_lr${lr}"
    echo "Microbatch $micro, accumulation $((128/micro)), peak LR $lr"
    if python -m vlm.train_vlm --stage align --config experiments/vlm_stage1_align.yaml \
        --llava_dir "/scratch/$USER/my_llm_data/llava_pretrain" --llava_limit 50000 \
        --llm_ckpt "$ckpt" --seed 0 --batch_size "$micro" --grad_accum "$((128/micro))" \
        --max_text_len 128 --learning_rate "$lr" --max_steps "$steps" --warmup_steps "$warm" \
        --benchmark_skip 3 --benchmark_json "$prefix.json" --no_wandb --log_every 10 \
        --val_every "$val" --val_batches "$((384/micro))" >"$prefix.log" 2>&1; then
        tail -1 "$prefix.log"
    elif grep -Eiq 'RESOURCE_EXHAUSTED|out of memory|CUDA_ERROR_OUT_OF_MEMORY' "$prefix.log"; then
        echo "Out of memory at $micro. See $prefix.log"
    else
        tail -30 "$prefix.log"
        exit 1
    fi
}
if [[ -z "${2:-}" ]]; then
    # No validation during timing. Skip three initial steps, measure fifteen.
    for micro in 4 8 16 32 64 128; do
        trial "$micro" 1e-3 18 3 18
    done
else
    case "$2" in 4|8|16|32|64|128) ;; *) echo "Invalid microbatch"; exit 1;; esac
    # Same 25,600 training examples and 384 validation examples at each rate.
    for lr in 3e-4 1e-3 2e-3; do
        trial "$2" "$lr" 200 10 199
    done
fi
python - "$out" <<'PY'
import json
import sys
from pathlib import Path

rows = [json.loads(p.read_text()) for p in Path(sys.argv[1]).glob("*.json")]
if not rows:
    sys.exit("No successful trials")
print("micro accum  peak_lr  img/s  median_ms  load%  JAX_peak_GiB  limit_GiB  val_loss")
for r in sorted(rows, key=lambda r: (r["micro"], r["peak_lr"])):
    def gib(key):
        return f"{r[key]/2**30:.2f}" if r[key] else "-"
    print(f"{r['micro']:5} {r['accum']:5} {r['peak_lr']:8g} {r['images_s']:6.1f} "
          f"{r['median_ms']:10.1f} {r['loader_pct']:6.1f} {gib('peak_bytes'):>13} "
          f"{gib('limit_bytes'):>10}  {r['val_loss'] if r['val_loss'] is not None else '-'}")
if rows[0]["val_loss"] is None:
    safe = [r for r in rows if r["peak_bytes"] and r["limit_bytes"]
            and r["peak_bytes"] <= 0.85 * r["limit_bytes"]]
    if safe:
        cutoff = 0.95 * max(r["images_s"] for r in safe)
        pick = min((r for r in safe if r["images_s"] >= cutoff), key=lambda r: r["micro"])
        print("Suggested microbatch:", pick["micro"], "accumulation:", pick["accum"])
    else:
        print("Check memory manually. No measured trial confirmed 15% allocator headroom.")
PY
