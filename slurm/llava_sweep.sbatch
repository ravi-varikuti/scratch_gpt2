#!/bin/bash
#SBATCH --job-name=llava_sweep
#SBATCH --partition=work1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-19
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export HF_HOME="/scratch/$USER/hf_cache" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TIKTOKEN_CACHE_DIR="$HF_HOME/tiktoken"
ckpt="${1:?Pass the annealed checkpoint}"
test -s "$ckpt" || { echo "Missing checkpoint: $ckpt"; exit 1; }
# Each block of five tasks tests all five learning rates for a single batch.
case "${2:-focused}" in
    focused)
        batches=(16 32 64 128)
        rates=(3e-3 4e-3 6e-3 8e-3 1.2e-2)
        ;;
    # Reproduce the first grid with sbatch --array=0-24 slurm/llava_sweep.sbatch CKPT original
    original)
        batches=(128 64 256 32 512)
        rates=(1e-3 3e-4 2e-3 1e-4 4e-3)
        ;;
    *) echo "Use focused or original"; exit 2 ;;
esac
idx=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
(( idx >= 0 && idx < ${#batches[@]} * ${#rates[@]} )) || exit 2
batch=${batches[idx / 5]}
# Preserve the original microbatch for overlapping trials.
micro=$((batch < 32 ? batch : 32))
lr=${rates[idx % 5]}
group="llava-sweep-${SLURM_ARRAY_JOB_ID}"
name="b${batch}_lr${lr}"
out="logs/llava_sweep_${SLURM_ARRAY_JOB_ID}"
mkdir -p "$out"
export WANDB_MODE=online
echo "Group $group | run $name | node $(hostname) | results $out"
python -m vlm.train_vlm --stage align --config experiments/vlm_stage1_align.yaml \
    --llava_dir "/scratch/$USER/my_llm_data/llava_pretrain" --llava_limit 50000 \
    --llm_ckpt "$ckpt" --seed 0 --batch_size "$micro" --grad_accum "$((batch / micro))" \
    --loader_workers 2 --prefetch 2 --max_text_len 128 --learning_rate "$lr" \
    --max_steps "$((32768 / batch))" --warmup_steps "$((2048 / batch))" \
    --fixed_eval --val_every "$((2048 / batch))" --val_batches "$((384 / micro))" \
    --benchmark_json "$out/$name.json" --log_every "$((1024 / batch))" \
    --project jax-robotics-vlm --wandb_group "$group" --run_name "$name"
python -m vlm.sweep_summary "$out"
