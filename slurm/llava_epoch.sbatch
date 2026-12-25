#!/bin/bash
#SBATCH --job-name=llava_epoch
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export HF_HOME="/scratch/$USER/hf_cache" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TIKTOKEN_CACHE_DIR="$HF_HOME/tiktoken" WANDB_MODE=online
ckpt="${1:?Pass the annealed LLM checkpoint}"
test -s "$ckpt" || { echo "Missing checkpoint: $ckpt"; exit 1; }
out="/scratch/$USER/my_llm_ckpts/llava_epoch_$SLURM_JOB_ID"
mkdir -p "$out"
echo "One epoch, native batch 32, peak LR 0.008 | checkpoints $out"
python -m vlm.train_vlm --stage align --config experiments/vlm_stage1_align.yaml \
    --llava_dir "/scratch/$USER/my_llm_data/llava_pretrain" --llm_ckpt "$ckpt" \
    --one_epoch --seed 0 --batch_size 32 --grad_accum 1 --learning_rate 0.008 \
    --loader_workers 2 --prefetch 2 --max_text_len 128 --log_every 25 \
    --val_every 1000 --val_batch_size 16 --val_batches 24 --ckpt_dir "$out" \
    --project jax-robotics-vlm --wandb_group llava-full-epoch \
    --run_name "align-b32-lr8e-3-$SLURM_JOB_ID"
