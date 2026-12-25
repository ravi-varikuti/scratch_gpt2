# Single-image SFT preparation

Run from the repository root on your HPC cluster. This CPU job uses scratch storage and the existing
`jax-ai-stack` environment. Missing PyArrow and ijson wheels go under the scratch dataset
directory, leaving the environment intact. If your account has a Hugging Face login, make
sure it is available under the cluster's scratch HF_HOME or via HF_TOKEN, especially for
ShareRobot's many small files. Public access is sufficient, subject to Hub rate limits.

```bash
mkdir -p logs
sbatch slurm/prepare_sft.sbatch --pilot
# Once the pilot completes, run the full selection
sbatch slurm/prepare_sft.sbatch
```

The pilot includes the complete COCO training ZIP and LLaVA JSON, two RoboPoint shards and
one TraceSpatial shard (~21 GB raw). It selects up to 100 records per category. The full
job reuses these files and adds ShareRobot and RefSpatial. Allow roughly 180–200 GB of
free scratch quota for raw files, generated ZIPs, metadata and temporary storage.
Re-submit the same command after an interruption. Completed sources are cached and the
current source is rebuilt if necessary. Only one preparation job can write at a time.

| Dataset | Selected content | Maximum conversations before validation |
|---|---|---:|
| [LLaVA-Instruct](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) | COCO train2017 subset of llava_v1_5_mix665k.json, [image mirror](https://huggingface.co/datasets/danasone/coco2017) | 200,000 |
| [RoboPoint](https://huggingface.co/datasets/wentao-yuan/robopoint-data) | [Community Parquet repack](https://huggingface.co/datasets/ChopinChen/Molmo2-ER-RoboPoint-parquet), object and region references normalized to 0–1000 | 75,000 each |
| [TraceSpatial](https://huggingface.co/datasets/VCG-EAI/TraceSpatial-Trace) | DROID waypoint QA, coordinates and depths retained as provided | 62,000 |
| [ShareRobot](https://huggingface.co/datasets/BAAI/ShareRobot) | Interaction boxes and gripper trajectories normalized to 0–1000 (3× train upsampling) | 6,500 each (19,500 train) |
| [RefSpatial](https://huggingface.co/datasets/JingkunAn/RefSpatial) | Single RGB view, 3D choice QA | 75,000 |
| Local SAM2+Depth Robotics *(optional)* | Multi-cam robot `<think>` spatial QA, 2D grasp points (0–1000), plans (5× train upsampling) | All available |
| Nemotron Embodied `<think>` *(optional)* | Text-only `<think>` manipulation & failure-recovery replay (`archive=null`) | 20,000 |

Caps are sampling targets, not guarantees. Verify each upstream dataset's terms before use.
The default selection excludes the general QA in RoboPoint and ShareRobot planning videos.
Use `--sources llava robopoint trace` for a smaller build. This replaces the combined
manifests with just the listed sources. Run the default job again to restore all sources.

## Output

Look in `/scratch/$USER/my_llm_data/vlm_sft_v1/{pilot,prepared}/`. Each line in
`train.jsonl` or `val.jsonl` has source, source_id, group, archive, image and conversations.
Read the image with `ZipFile(directory / row["archive"]).read(row["image"])`.
The image member name is its SHA-256 digest. Preserve all user/assistant turns in order.
Source-specific coordinate formats are retained except for ShareRobot. No model training
or tokenization is performed. The existing robotics JSONL loader expects a different
schema and requires a ZIP-backed conversation adapter before training this mixture.

A deterministic hash reserves about 1% of groups for validation. Groups use the image ID,
scene, or episode when available. Identical image bytes link groups across sources.
This does not detect visually similar frames or re-encoded duplicates. Check
`summary.json` for realized split sizes and rejects before training. Shuffle the combined
training records since the manifest is stored in source order.
