# Pure-JAX LLM Pretraining & Scaling Laws Lab

A minimal, framework-free **pure-JAX** LLM pretraining codebase (no Flax/Equinox/Hydra) built to study what actually matters in modern pretraining — optimization, modern Transformer upgrades, $\mu$P zero-shot LR transfer, Chinchilla IsoFLOP scaling laws, critical batch size, GQA/WSD, and GPU Roofline systems engineering.

![Chinchilla IsoFLOP Scaling Laws](figures/fig3_chinchilla_scaling.png)

---

## Highlights & Empirical Findings (60+ Controlled Runs on FineWeb-Edu)

Full tables and lab notes live in **[EXPERIMENTS.md](EXPERIMENTS.md)**.

| Round | Experiment | Key Empirical Result |
| :---: | :--- | :--- |
| **1** | **Optimization & GPT-2 → Mini-Llama** (`51M`, 1B tok) | Vanilla GPT-2 (`3.7009`) → **RoPE (`-0.090`) + QK-Norm (`-0.057`) + SwiGLU (`-0.023`) + RMSNorm + `lr=1e-3`** → **`3.4880`** (**`-0.213` nats**, ~20% lower PPL). |
| **2** | **SP vs. $\mu$P Zero-Shot LR Transfer** (`d256 → d1024`) | Standard Parameterization optimal LR drifted left by exact $1/d_{\text{model}}$ (`4e-3 → 2e-3 → 1e-3`); **$\mu$P** stayed vertically locked at `4e-3` across a 4× width jump. |
| **3** | **Chinchilla IsoFLOP Scaling** ($3\times10^{16} \to 10^{18}$ FLOPs) | Fitted 3 IsoFLOP valleys and predicted $C_4 = 10^{18}$ (`3.3×` extrapolation) **before training**: predicted **`3.2665`**, measured **`3.2681`** (`124M` × `1.97B` tok, **`0.05%` error**!). |
| **4** | **Critical Batch Size** (`32k → 512k` tok/step) | Clean sweet spot at **`64k–128k`** tok/step (`3.5985` / `3.6102`); sharp cliff past $B_{\text{crit}}$ at `256k` (`3.7529`) and `512k` (`3.9731`) invariant to LR. |
| **5** | **GQA & WSD Schedule** (`655M` tok) | `GQA (kv=2)` gave **4× smaller KV-cache**; `WSD` enabled horizon-free training. |
| **Sys** | **KV-Cached Decoding** | Static `jax.lax.scan` KV-cache jumped V100 decode **`101 → 801 tok/s` (`8×`)** by eliminating per-token CPU–GPU syncs. |

### Visual Summary of All Rounds

**Round 1 — Optimization & Architecture Ladder**
![Round 1 Ablations](figures/fig1_ablations_r1.png)

**Round 2 — Standard Parameterization vs. $\mu$P Zero-Shot LR Transfer**
![SP vs muP Transfer](figures/fig2_mup_transfer.png)

**Rounds 4 & 5 — Critical Batch Size Cliff & GQA / WSD Practical Tradeoffs**
![Critical Batch Size and GQA/WSD](figures/fig4_batch_and_gqa_wsd.png)

> **Future Work:** Run full-scale `cuDNN` FlashAttention (`use_flash_attn: true`) + selective remat pretraining experiments on A100/H200 GPUs (already wired in `model.py` and verified numerically).

---

## 1. Repository Layout

```text
.
├── config.py              # Frozen dataclasses (GPTConfig, TrainConfig) + inheriting YAML loader
├── model.py               # Pure-JAX Transformer (vmap/lax.scan, RMSNorm, RoPE, SwiGLU, QK-Norm, GQA, muP, FlashAttn)
├── optim.py               # Cosine & WSD AdamW, key-name weight decay mask, muP multi_transform, FP16 loss scaler
├── data.py                # Zero-copy np.memmap ShardedTokenLoader with exact multi-host resume state
├── prepare_data.py        # Multithreaded tiktoken pre-tokenizer (local text or FineWeb-Edu 10BT -> uint16 .bin)
├── train.py               # Modern JAX SPMD loop (Mesh + NamedSharding), exact resume, FLOPs & W&B logging
├── generate.py            # Static KV-cached autoregressive text generator fused inside jax.lax.scan
├── fit_scaling_law.py     # IsoFLOP parabola & Chinchilla power-law fitter
├── bench_tricks.py        # Standalone V100/A100 micro-benchmark (selective remat, fused matmuls, FlashAttn, chunked CE)
├── summarize.py           # W&B API leaderboard puller (Markdown & CSV)
├── experiments/           # Inheriting YAML configs for every round (baseline, mup, scaling, batch_size, round5, flagship)
├── figures/               # Publication-grade scaling-law plots & plotting script
├── slurm/                 # Multi-GPU / multi-node Slurm launchers (V100, A100, H200) + free_gpus.py
├── EXPERIMENTS.md         # Complete lab notebook across Rounds 1–5
└── reading_list.bib       # Core pretraining & scaling-law papers (BibTeX)
```

---

## 2. Key JAX & Systems Patterns

* **Stacked layers (`vmap` + `lax.scan`):** `params["blocks"]` has leading shape `(n_layers, ...)`, so XLA compiles **one** transformer block instead of unrolling `n_layers` copies.
* **Modern SPMD (`Mesh` + `NamedSharding`):** Zero `pmap` boilerplate — `batch_sharding = NamedSharding(mesh, P(None, "data", None))` shards microbatches across 1–16+ GPUs (single-node or multi-node via `jax.distributed.initialize()`), and XLA inserts NCCL `AllReduce` automatically.
* **Mixed precision:** Master weights stay `float32`; matmuls run in `float16` (V100 + dynamic loss scaling) or `bfloat16` (A100/H200 + cuDNN FlashAttention), while LayerNorm/RMSNorm, RoPE, softmax, and logits stay `float32`.
* **Key-name weight decay & $\mu$P masking:** Uses `jax.tree_util.tree_map_with_path` (not `arr.ndim >= 2`, which misfires on `vmap`-stacked 1D biases) and `optax.multi_transform` for $\mu$P `1/width` hidden LR scaling.
* **Exact resumable checkpointing:** Atomically saves `step`, `params`, `opt_state`, `scaler`, `train_loader` `(shard_idx, base_pos)`, `val_loader` RNG state, and `wandb_run_id` (`resume="allow"`).

---

## 3. Quickstart

### Install
```bash
git clone https://github.com/ravi-varikuti/scratch_gpt2.git
cd scratch_gpt2
pip install -r requirements.txt
```
*(Install the CUDA-enabled `jax[cuda12]` wheel matching your GPU driver.)*

### Local GPU Smoke Test
```bash
# 1. Tokenize local data.txt -> data/local/{train,val}_0000.bin
python prepare_data.py --dataset local --out_dir data/local

# 2. Run a 20-step smoke test with any YAML config + CLI overrides
python train.py \
  --config experiments/baseline_v2.yaml \
  --data_dir data/local --n_layers 4 --d_model 128 --hidden_dim 352 \
  --num_heads 4 --seq_len 64 --micro_batch_size 8 --grad_accum_steps 2 \
  --max_steps 20 --no_wandb
```

### Pre-Tokenize FineWeb-Edu (`sample-10BT`) & Train on Slurm
```bash
# Stream & tokenize 10B tokens into uint16 .bin shards (~20 GB on /scratch)
sbatch slurm/prepare_data.sbatch

# Launch any YAML experiment (supports single-node & multi-node via srun)
sbatch --job-name=b5_mini_llama slurm/run_exp.sbatch experiments/b5_mini_llama.yaml

# Run on A100/H200 with native BF16 + FlashAttention
sbatch --gres=gpu:a100:2 slurm/run_exp.sbatch experiments/flagship_320m.yaml
```

### Generate Text (KV-Cached `lax.scan` Decoding)
```bash
python generate.py --self_test   # Verify KV-cache matches full gpt_forward to ~1e-7

python generate.py \
  --config experiments/scaling/n85m.yaml \
  --ckpt /path/to/latest.pkl \
  --prompt "In physics, the law of conservation of energy states that" \
  --max_new_tokens 150 --temperature 0.8 --top_k 40
```

### Pull W&B Leaderboards Locally
```bash
python summarize.py                          # List all W&B groups
python summarize.py --group isoflop_c4_1e18  # Sorted Markdown leaderboard
```

---

## License
[MIT](LICENSE)
