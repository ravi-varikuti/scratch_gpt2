#!/bin/bash
#SBATCH --job-name=llava_bench
#SBATCH --partition=work1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# sbatch slurm/llava_bench.sbatch CHECKPOINT [loaders|MICROBATCH_FOR_LR_SWEEP]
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
    local workers=${6:-0} depth=${7:-0} tag=${8:-}
    local prefix="$out/${tag}m${micro}_lr${lr}"
    echo "Decoder threads $workers, prefetch $depth, log $prefix.log"
    echo "Microbatch $micro, accumulation $((128/micro)), peak LR $lr"
    if python -m vlm.train_vlm --stage align --config experiments/vlm_stage1_align.yaml \
        --llava_dir "/scratch/$USER/my_llm_data/llava_pretrain" --llava_limit 50000 \
        --llm_ckpt "$ckpt" --seed 0 --batch_size "$micro" --grad_accum "$((128/micro))" \
        --max_text_len 128 --learning_rate "$lr" --max_steps "$steps" --warmup_steps "$warm" \
        --loader_workers "$workers" --prefetch "$depth" \
        --benchmark_skip 3 --benchmark_json "$prefix.json" --no_wandb --log_every 10 \
        --val_every "$val" --val_batches "$((384/micro))" >"$prefix.log" 2>&1; then
        tail -1 "$prefix.log"
    elif [[ -z "$tag" ]] && grep -Eiq 'RESOURCE_EXHAUSTED|out of memory|CUDA_ERROR_OUT_OF_MEMORY' "$prefix.log"; then
        echo "Out of memory at $micro. See $prefix.log"
    else
        tail -30 "$prefix.log"
        exit 1
    fi
}
if [[ "${2:-}" == loaders ]]; then
    # Repeat in reverse order to bookend the comparison with synchronous baselines.
    # The producer itself handles decoding in prefetch-only mode (0 decoder threads).
    for round in 1 2; do
        modes=(sync prefetch 2 4 8)
        if [[ $round == 2 ]]; then modes=(8 4 2 prefetch sync); fi
        for mode in "${modes[@]}"; do
            case "$mode" in
                sync) workers=0; depth=0 ;;
                prefetch) workers=0; depth=2 ;;
                *) workers=$mode; depth=2 ;;
            esac
            echo "Round $round, loader $mode"
            trial 128 1e-3 33 3 33 "$workers" "$depth" "r${round}_${mode}_"
        done
    done
elif [[ -z "${2:-}" ]]; then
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

rows = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.json"))]
if not rows:
    sys.exit("No successful trials")
if any(r["prefetch"] for r in rows):
    from statistics import mean
    groups = {}
    for r in rows:
        groups.setdefault((r["workers"], r["prefetch"]), []).append(r)
    if len(groups) != 5 or any(len(g) != 2 for g in groups.values()):
        sys.exit("Incomplete loader comparison")
    baseline = mean(r["images_s"] for r in groups[0, 0])
    print("workers depth  img/s (runs 1,2)  mean_img/s speedup input_ms  wait%  JAX_GiB")
    for (workers, depth), pair in sorted(groups.items()):
        speeds = [r["images_s"] for r in pair]
        speed = mean(speeds)
        peak = max(r["peak_bytes"] or 0 for r in pair)
        mem = f"{peak/2**30:.2f}" if peak else "-"
        print(f"{workers:7} {depth:5} {speeds[0]:8.1f} {speeds[1]:8.1f} {speed:11.1f} "
              f"{speed/baseline:6.2f}x {mean(r['input_ms'] for r in pair):8.1f} "
              f"{mean(r['loader_pct'] for r in pair):6.1f} {mem:>8}")
    print("Input wait includes host stacking and device transfer dispatch visible to the training thread.")
    print("Final loss range:", min(r["final_loss"] for r in rows), max(r["final_loss"] for r in rows))
    sys.exit(0)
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
