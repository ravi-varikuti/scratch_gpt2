#!/bin/bash
#SBATCH --job-name=llava_eval
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=gpu_type_a100_80gb
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export HF_HOME="/scratch/$USER/hf_cache" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TIKTOKEN_CACHE_DIR="$HF_HOME/tiktoken" WANDB_MODE=online
ckpt="${1:?Pass a trusted full-epoch best.pkl or latest.pkl}"
test -s "$ckpt" || { echo "Missing checkpoint: $ckpt"; exit 1; }
out="logs/llava_eval_$SLURM_JOB_ID"
echo "Evaluation output: $out"
python -m vlm.eval_alignment --checkpoint "$ckpt" --out "$out" \
    --llava_dir "/scratch/$USER/my_llm_data/llava_pretrain" \
    --seed 0 --selection_count 384 --max_text_len 128 --batch_size 16 \
    --captions 24 --max_new_tokens 48 --wandb
