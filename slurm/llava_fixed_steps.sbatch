#!/bin/bash
#SBATCH --job-name=llava_fixed
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --array=0-29
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -eo pipefail

# Every trial gets exactly 1,000 optimizer updates. Only native training batch size and peak LR vary.
batches=(16 32 64 128 256 512)
rates=(2e-3 4e-3 6e-3 8e-3 1.2e-2)
idx=${SLURM_ARRAY_TASK_ID:?Submit via sbatch}
(( idx >= 0 && idx < ${#batches[@]} * ${#rates[@]} )) || exit 2
batch=${batches[idx / 5]}
lr=${rates[idx % 5]}
group="llava-fixed-${SLURM_ARRAY_JOB_ID}"
name="b${batch}_lr${lr}"
out="logs/llava_fixed_${SLURM_ARRAY_JOB_ID}"
ckpt="${1:?Pass the annealed LLM checkpoint}"
test -s "$ckpt" || { echo "Missing checkpoint: $ckpt"; exit 1; }

module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export HF_HOME="/scratch/$USER/hf_cache" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TIKTOKEN_CACHE_DIR="$HF_HOME/tiktoken" WANDB_MODE=online
mkdir -p "$out"
echo "Group $group | $name | 1000 updates | $((1000 * batch)) images | $(hostname)"
python -m vlm.train_vlm --stage align --config experiments/vlm_stage1_align.yaml \
    --llava_dir "/scratch/$USER/my_llm_data/llava_pretrain" --llm_ckpt "$ckpt" \
    --seed 0 --batch_size "$batch" --grad_accum 1 \
    --loader_workers 2 --prefetch 2 --max_text_len 128 --learning_rate "$lr" \
    --fixed_step_sweep --max_steps 1000 --warmup_steps 50 --log_every 10 \
    --fixed_eval --val_every 50 --val_batch_size 16 --val_batches 24 \
    --benchmark_json "$out/$name.json" \
    --project jax-robotics-vlm --wandb_group "$group" --run_name "$name"
python -m vlm.sweep_summary "$out"
