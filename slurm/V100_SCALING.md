# V100 scaling on Palmetto

Run from the repo root on the login node. Slurm starts one JAX process per host with two visible V100s. The global mesh includes both GPUs on every host.
Use the same GPU memory class throughout a comparison.

```bash
bash slurm/submit_v100_scale.sh
# Optional alternatives to the default sweep
bash slurm/submit_v100_scale.sh 2 4
V100_GB=32 bash slurm/submit_v100_scale.sh 2 4 8
PARALLEL=1 bash slurm/submit_v100_scale.sh
```

The default six jobs use 2, 4, 8, 16, 32 and 64 V100 16 GB GPUs. Dependencies
(`afterok`) prevent overlap and cancel dependent runs if a smaller run fails. Parallel mode issues
six independent requests, potentially competing for 126 GPUs. Slurm policy and
available nodes determine when each starts. Each allocation has a 30-minute limit.

The launcher prints the results directory and job IDs. Use the printed directory:

```bash
squeue -u "$USER"
python -m slurm.v100_summary logs/v100_16gb_XXXXXXXX
```

Use the activated jax-ai-stack environment or any Python 3.10+ environment for the
summary. Each finished run writes gN.json atomically. Each Slurm log ends with a
summary of available results. Inspect nccl_*.log for the network transport and
gN_JOBID.out for device mapping, errors and timings. Check for a Volta-compatible
CUDA/JAX build if initialization fails on SM70.

- FP32 all-reduce, all-gather and reduce-scatter use 4 KiB, 1 MiB, 16 MiB and
  64 MiB logical payloads. Bandwidth is payload divided by median elapsed time.
  For gather this is the full output size and for scatter the full local input.
  These are application rates, not physical link speeds.
- The FP32 sharded matrix product uses fixed global shapes (1024 × 4096) and
  (4096 × 1024), including a sum across ranks. Every rank checks its actual
  results against deterministic expected values before timing.
- Transformer weak scaling uses the repository's curation_124m_base configuration
  (114,151,680 parameters), with FP16, rematerialization and standard attention.
  Four sequences of length 512 per GPU give 2,048 tokens/GPU/update. Each step
  includes forward, backward, distributed gradient reduction and AdamW. Inputs
  cycle through four rank-specific synthetic batches resident on device. No data
  downloads, disk I/O, training checkpoints or W&B are needed.
- Each trial times 30 synchronized iterations following warmup. The slowest
  rank's time per iteration is used. Training speedup is total tokens/sec divided
  by the 2-GPU result. Efficiency divides speedup by GPU count / 2. Without a
  baseline, the summary leaves speedup and efficiency blank. Skipped FP16
  updates or nonfinite losses fail the trial.
