#!/bin/bash
#SBATCH --job-name=prepare_sft
#SBATCH --partition=work1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.out
# CPU-only. Optional --pilot runs a reduced image and annotation check.
set -eo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate jax-ai-stack
export HF_HOME="/scratch/$USER/hf_cache" HF_HUB_DOWNLOAD_TIMEOUT=300 HF_HUB_ETAG_TIMEOUT=60
export HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
root="/scratch/$USER/my_llm_data/vlm_sft_v1"
mkdir -p "$root"
exec 9>"$root/.prepare.lock"
flock -n 9 || { echo "SFT preparation is already running"; exit 1; }
df -h "$root"
# Isolate any missing optional readers from the training environment.
export PYTHONPATH="$root/readers:${PYTHONPATH:-}"
for package in pyarrow ijson; do
    if ! python -c "import $package" 2>/dev/null; then
        python -m pip install --only-binary=:all: --no-deps --target "$root/readers" "$package"
    fi
done
EXTRA_ARGS=()
# Auto-include local SAM2+Depth robotics JSONL and Nemotron embodied <think> shards if present on scratch
ROBOTICS_JSONL="/scratch/$USER/my_llm_data/robotics_vision_data/robotics_vlm_dataset.jsonl"
if [[ -f "$ROBOTICS_JSONL" ]]; then
    EXTRA_ARGS+=(--robotics_jsonl "$ROBOTICS_JSONL" --robotics_repeat 5)
fi
shopt -s nullglob
EMBODIED_SHARDS=(/scratch/$USER/my_llm_data/synth/embodied_shard_*.jsonl)
if (( ${#EMBODIED_SHARDS[@]} > 0 )); then
    EXTRA_ARGS+=(--embodied_synth_jsonl "${EMBODIED_SHARDS[@]}" --embodied_cap 20000)
fi

python -m vlm.prepare_sft --root "$root" --share_repeat 3 "${EXTRA_ARGS[@]}" "$@"
