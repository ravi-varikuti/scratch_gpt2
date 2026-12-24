#!/bin/bash
#SBATCH --job-name=llava_smoke
#SBATCH --partition=work1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export HF_HOME="/scratch/$USER/hf_cache"
export TIKTOKEN_CACHE_DIR="$HF_HOME/tiktoken"
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
ckpt="${1:-}"
if [[ -z "$ckpt" ]]; then
    shopt -s nullglob
    candidates=("$HOME"/ckpts/*anneal*320m*.pkl /scratch/"$USER"/my_llm_ckpts/anneal_320m_robotics*/latest.pkl)
    if (( ${#candidates[@]} != 1 )); then
        printf 'Pass the annealed checkpoint as argument. Candidates: %s\n' "${candidates[@]}"
        exit 1
    fi
    ckpt="${candidates[0]}"
fi
test -s "$ckpt" || { echo "Missing checkpoint $ckpt"; exit 1; }
python -m vlm.train_vlm --stage align --config experiments/vlm_stage1_align.yaml \
    --llava_dir "/scratch/$USER/my_llm_data/llava_pretrain" --llava_limit 5000 \
    --llm_ckpt "$ckpt" --ckpt_dir "/scratch/$USER/my_llm_ckpts/llava_smoke_$SLURM_JOB_ID" \
    --batch_size 4 --grad_accum 2 --max_text_len 128 --max_steps 10 --warmup_steps 2 \
    --val_every 5 --val_batches 2 --log_every 1 --no_wandb
