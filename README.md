# Pure-JAX GPT Pretraining & Ablation Lab

A minimal, framework-free **pure-JAX** LLM pretraining codebase designed to deeply understand what actually matters in pretraining (optimization, stability, modern architecture upgrades, and scaling) while practicing modern JAX (`vmap`, `lax.scan`, `jax.sharding`, mixed precision) on Clemson’s **Palmetto** cluster (V100 32GB & A100).

---

## 1. Repository Layout

```text
my_llm/
├── config.py              # Frozen dataclasses (GPTConfig, TrainConfig) + inheriting YAML loader
├── model.py               # Pure-JAX Transformer (scanned blocks + RMSNorm, RoPE, SwiGLU, QK-Norm flags)
├── optim.py               # Warmup cosine AdamW, key-name weight decay mask, FP16 dynamic loss scaler, grad accum
├── data.py                # Zero-copy np.memmap ShardedTokenLoader (single-node & multi-node disjoint offsets)
├── prepare_data.py        # Multithreaded tiktoken pre-tokenizer (local data.txt or FineWeb-Edu 10BT -> uint16 .bin)
├── train.py               # Modern JAX SPMD training loop (Mesh + NamedSharding), W&B logging, atomic checkpoints
├── experiments/           # Git-tracked YAML configs inheriting from baseline.yaml (Suite A & Suite B)
└── slurm/                 # Palmetto Slurm scripts (data prep, run_exp.sbatch, V100 single/multi-node, A100)
```

---

## 2. Key Engineering & JAX Design Choices

### Model & Memory (`model.py`)
* **Stacked layers (`vmap` + `lax.scan`):** `init_gpt_params` uses `jax.vmap` to give every block weight a leading `(n_layers, ...)` axis, and `gpt_forward` uses `jax.lax.scan` over `params["blocks"]`. XLA compiles **one** transformer block instead of unrolling `n_layers` copies.
* **Tensor Core vocab padding:** `vocab_size = 50304` (GPT-2’s `50257` rounded up to a multiple of 64) keeps the output projection aligned for V100/A100 Tensor Cores.
* **Mixed precision (V100 FP16 vs. A100 BF16):**
  * Master weights always stay in `float32`. `gpt_forward` casts weights to `compute_dtype` (`float16` on V100, `bfloat16` on A100) on the fly.
  * **LayerNorm / RMSNorm, RoPE rotations, attention softmax, and final logits** stay in `float32` so reductions and squaring never overflow FP16 (`max = 65,504`) or lose mantissa precision.
* **Activation checkpointing (`use_remat`):** Wraps each scanned block in `jax.checkpoint(block_fn, static_argnums=(2,))` to trade ~25–30% extra compute for 5–10× lower activation VRAM when scaling context length or depth.

### Optimization & Stability (`optim.py`)
* **Warmup Cosine Decay:** Linearly ramps LR `0 → peak_lr` over `warmup_steps` (lets Adam’s variance estimate $v_t$ stabilize), then cosine-decays to `0.1 × peak_lr`.
* **Decoupled AdamW + Weight Decay Masking:** Applies `weight_decay` only to weight matrices and embeddings — never to biases (`b1, b2`) or norm gains/biases (`gamma*, beta*, q_gamma, k_gamma`). Because `vmap` stacks 1D biases to shape `(n_layers, D)` (`ndim == 2`), `make_weight_decay_mask` checks **pytree leaf key names** via `tree_map_with_path` rather than `arr.ndim >= 2`.
* **Dynamic FP16 Loss Scaling (V100):** Multiplies loss by `scale` (starting at `65536.0`) before backprop to prevent small FP16 gradients from underflowing to `0`, then unscales in `float32`. If any gradient is non-finite (`inf`/`nan`), `jnp.where(grads_finite, new, old)` skips the update cleanly inside `jit` and halves `scale`. Automatically becomes a no-op (`scale = 1.0`) for `float32` and `bfloat16` (A100).
* **Gradient Accumulation (`lax.scan`):** Accumulates microbatch gradients in `float32` across `grad_accum_steps` so you can keep **global `tokens/step` fixed** across different GPU counts/VRAM sizes:
  $$\text{tokens/step} = \text{micro\_batch\_size} \times \text{grad\_accum\_steps} \times \text{seq\_len}$$

### Modern Multi-GPU & Multi-Node JAX (`train.py`)
* Replaces legacy `jax.pmap` with **`Mesh` + `NamedSharding` + `PartitionSpec`**:
  * `replicated = NamedSharding(mesh, P())` for `params`, `opt_state`, `scaler`.
  * `batch_sharding = NamedSharding(mesh, P(None, "data", None))` shards only the `micro_batch_size` axis across GPUs.
  * XLA’s GSPMD compiler automatically inserts NCCL `AllReduce` on gradients and loss.
* Under multi-node Slurm (`srun`, `SLURM_NTASKS > 1`), `jax.distributed.initialize()` connects hosts automatically, and `jax.make_array_from_process_local_data` stitches each host’s local batch slice into one global sharded array.

### Zero-Copy Pre-Tokenized Data (`prepare_data.py` & `data.py`)
* `prepare_data.py` streams `HuggingFaceFW/fineweb-edu` (`sample-10BT`), tokenizes using `tiktoken`’s multithreaded Rust backend (`encode_ordinary_batch`), and writes `uint16` shards (`val_0000.bin`, `train_0001.bin`, …; 100M tokens = 200 MB each).
* `ShardedTokenLoader` uses `np.memmap` for zero-copy sequential streaming (100% token coverage with zero repeats in 1 epoch; disjoint offsets across multi-node hosts). Validation uses `sample_random_batch()` on `val_0000.bin`.

---

## 3. Quickstart

### Local GPU Smoke Test
```bash
# 1. Tokenize local data.txt -> data/local/{train,val}_0000.bin
python prepare_data.py --dataset local --out_dir data/local

# 2. Run a 20-step smoke test with any YAML config + CLI overrides
python train.py \
  --config experiments/b5_mini_llama.yaml \
  --data_dir data/local --n_layers 4 --d_model 128 --hidden_dim 352 \
  --num_heads 4 --seq_len 64 --micro_batch_size 8 --grad_accum_steps 2 \
  --max_steps 20 --no_wandb
```

### Palmetto Setup & Data Prep (One-Time)
```bash
git clone git@github.com:ravi-varikuti/scratch_gpt2.git ~/my_llm
cd ~/my_llm

# One-time W&B login (in jax-ai-stack env)
conda activate jax-ai-stack
wandb login

# Stream & tokenize FineWeb-Edu 10BT onto /scratch/$USER/my_llm_data/fineweb_edu (~20 GB, ~1 hr on 16 CPUs)
sbatch slurm/prepare_data.sbatch
tail -f logs/prep_fineweb_*.out
```

### Running Experiments on Palmetto
Use [slurm/run_exp.sbatch](file:///home/ravi/my_llm/slurm/run_exp.sbatch) with any YAML in `experiments/`:

```bash
# Single experiment (2x V100 FP16)
sbatch --job-name=b5_mini_llama slurm/run_exp.sbatch experiments/b5_mini_llama.yaml

# Run on A100 with native BF16 (just override --gres and --dtype)
sbatch --job-name=b5_a100 --gres=gpu:a100:2 slurm/run_exp.sbatch experiments/b5_mini_llama.yaml --dtype bfloat16

# Submit all Suite A + Suite B ablations at once (skips baseline.yaml)
for cfg in experiments/a[0-9]*.yaml experiments/b[0-9]*.yaml; do
  name=$(basename "$cfg" .yaml)
  sbatch --job-name="$name" slurm/run_exp.sbatch "$cfg"
done
```

---

## 4. Experiment Matrix

**Baseline (`experiments/baseline.yaml`):** Vanilla GPT-2 (`8L, 512D, 8H, H=2048`, **~51M params**), `seq_len=512`, `65,536` tokens/step (`32 × 4 × 512`), `15,000` steps (**~1B tokens**, Chinchilla-optimal ~20 tok/param), `lr=3e-4`, `wd=0.1`, `beta2=0.95`, `warmup=200`.

### Suite A — Optimization & Stability
| Config | Override vs. Baseline | Question Answered |
| :--- | :--- | :--- |
| `a1_lr_6e-4.yaml` | `learning_rate: 6e-4` | Is `3e-4` under-training a 51M model? |
| `a1_lr_1e-3.yaml` | `learning_rate: 1e-3` | Near-optimal LR for ~50M scale? |
| `a1_lr_2e-3.yaml` | `learning_rate: 2e-3` | Where is the edge of stability / divergence? |
| `a2_wd_0.yaml` | `weight_decay: 0.0` | Does weight decay improve 1-epoch `val/loss`? |
| `a3_beta2_0999.yaml` | `beta2: 0.999` | Why do modern LLMs use `0.95` over `0.999`? |
| `a3_no_warmup.yaml` | `warmup_steps: 0` | What happens to early `grad_norm` & loss without warmup? |
| `a4_no_res_init.yaml` | `use_residual_init: false` | Does GPT-2’s $1/\sqrt{2L}$ init scaling matter? |

### Suite B — GPT-2 → Modern LLM ("Mini-Llama")
| Config | Override vs. Baseline | Question Answered |
| :--- | :--- | :--- |
| `b1_rmsnorm.yaml` | `use_rmsnorm: true` | LayerNorm → RMSNorm (speed & quality) |
| `b2_rope.yaml` | `use_rope: true` | Learned `pos_emb` → Rotary Position Embeddings |
| `b3_swiglu.yaml` | `use_swiglu: true, hidden_dim: 1408` | GELU → SwiGLU gated MLP (iso-param) |
| `b4_qk_norm.yaml` | `use_qk_norm: true` | RMSNorm on `Q, K` before attention logits |
| `b5_mini_llama.yaml` | All 4 combined (`hidden_dim: 1408`) | Total gain of modern LLM stack at `lr=3e-4` |
| `b6_mini_llama_lr1e-3.yaml` | All 4 combined + `lr: 1e-3` | Does QK-Norm + modern arch unlock higher LR? |

### Adding a New Ablation
Create a 4-line YAML in `experiments/` inheriting from `baseline.yaml` (or any other config):
```yaml
base: b5_mini_llama.yaml
run_name: b7_mini_llama_lr2e-3
train:
  learning_rate: 2.0e-3
```
Unknown keys raise a `ValueError` immediately at startup.

---

## 5. Reading Your W&B Dashboard
* **`val/loss` vs. `tokens_seen`:** Primary metric for fair comparison across architectures, LRs, and batch sizes.
* **`train/loss` vs. `val/loss`:** Should sit nearly on top of each other during 1-epoch FineWeb-Edu pretraining.
* **`train/grad_norm`:** Healthy runs settle around `0.3–1.2`. Repeated spikes `> 3–5` signal LR instability (compare `a1_lr_2e-3` vs. `b4_qk_norm`).
* **`train/loss_scale` & `train/skipped`:** Occasional skipped steps early in FP16 are normal; frequent skips mean numerical instability.
* **`perf/tokens_per_sec`:** Tracks hardware efficiency across V100 / A100 / multi-node runs.
