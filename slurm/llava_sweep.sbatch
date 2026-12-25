#!/bin/bash
#SBATCH --job-name=llava_sweep
#SBATCH --partition=work1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-24%5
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
batches=(128 64 256 32 512)
rates=(1e-3 3e-4 2e-3 1e-4 4e-3)
idx=${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}
(( idx >= 0 && idx < 25 )) || exit 2
batch=${batches[idx / 5]}
lr=${rates[idx % 5]}
group="llava-sweep-${SLURM_ARRAY_JOB_ID}"
name="b${batch}_lr${lr}"
out="logs/llava_sweep_${SLURM_ARRAY_JOB_ID}"
mkdir -p "$out"
export WANDB_MODE=online
echo "Group $group | run $name | node $(hostname) | results $out"
python -m vlm.train_vlm --stage align --config experiments/vlm_stage1_align.yaml \
    --llava_dir "/scratch/$USER/my_llm_data/llava_pretrain" --llava_limit 50000 \
    --llm_ckpt "$ckpt" --seed 0 --batch_size 32 --grad_accum "$((batch / 32))" \
    --loader_workers 2 --prefetch 2 --max_text_len 128 --learning_rate "$lr" \
    --max_steps "$((32768 / batch))" --warmup_steps "$((2048 / batch))" \
    --fixed_eval --val_every "$((2048 / batch))" --val_batches 12 \
    --benchmark_json "$out/$name.json" --log_every "$((1024 / batch))" \
    --project jax-robotics-vlm --wandb_group "$group" --run_name "$name"
python -m vlm.sweep_summary "$out"
