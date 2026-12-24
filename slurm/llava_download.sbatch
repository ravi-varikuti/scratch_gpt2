#!/bin/bash
#SBATCH --job-name=llava_download
#SBATCH --partition=work1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export HF_HOME="/scratch/$USER/hf_cache"
export TIKTOKEN_CACHE_DIR="$HF_HOME/tiktoken"
export LLAVA_DIR="/scratch/$USER/my_llm_data/llava_pretrain"
export HF_HUB_DOWNLOAD_TIMEOUT=180
mkdir -p "$LLAVA_DIR" "$TIKTOKEN_CACHE_DIR"
python -u - <<'PY'
import os
from huggingface_hub import hf_hub_download
for filename in ("blip_laion_cc_sbu_558k.json", "images.zip"):
    print(hf_hub_download("liuhaotian/LLaVA-Pretrain", filename, repo_type="dataset",
                          local_dir=os.environ["LLAVA_DIR"]))
import tiktoken
from transformers import SiglipVisionModel
tiktoken.get_encoding("gpt2")
SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
from vlm.llava_data import LLaVAAlignment
train, val = LLaVAAlignment.splits(os.environ["LLAVA_DIR"], 224, 128, 0, limit=5000)
print("Train/val pairs", len(train), len(val))
for ds in (train, val):
    images, _, _, mask = ds.sample_batch(8)
    assert images.shape == (8, 224, 224, 3) and (mask.sum(axis=1) > 0).all()
print("LLaVA download and sample decode passed")
PY
