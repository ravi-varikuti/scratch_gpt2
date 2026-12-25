# Pretraining Experiments Lab Notebook

Running log of controlled ablations on a multi-GPU Slurm cluster (`FineWeb-Edu`, `uint16` shards on `/scratch`, pure JAX SPMD).

---

## Round 1 — Suite A (Optimization) & Suite B (GPT-2 → Mini-Llama)

* **Date:** 2026-12-20
* **Hardware:** 2× V100 32GB per run, `float16` mixed precision + dynamic loss scaling (`0` skipped steps across runs, ~85k tok/s, ~3.2 hrs/run)
* **Fixed Budget:** `15,000` steps × `65,536` tokens/step (`micro_batch=32`, `grad_accum=4`, `seq_len=512`) ≈ **~1B tokens** (Chinchilla-optimal ~20 tok/param for ~51M params)
* **Baseline (`experiments/baseline.yaml`):** Vanilla GPT-2 (`8L, 512D, 8H, H=2048`), `lr=3e-4`, `wd=0.1`, `beta2=0.95`, `warmup=200`, `use_residual_init=True`
* **Evaluation:** All 14 runs evaluated at step `14,750` on the **exact same** 10-batch validation slice from `val_0000.bin`.

### Results Leaderboard

| Rank | Run | Config Override vs. Baseline | `val_loss` @ 14,750 | $\Delta$ vs. Baseline | PPL ($e^{\text{loss}}$) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **1** | **`b6_mini_llama_lr1e-3`** | **RMSNorm + RoPE + SwiGLU(1408) + QK-Norm + `lr=1e-3`** | **`3.4880`** | **`-0.2129`** | **32.7** |
| 2 | `a1_lr_2e-3` | `lr=2e-3` (vanilla GPT-2) | `3.5391` | `-0.1618` | 34.4 |
| 3 | `a1_lr_1e-3` | `lr=1e-3` (vanilla GPT-2) | `3.5628` | `-0.1381` | 35.3 |
| 4 | `b5_mini_llama` | RMSNorm + RoPE + SwiGLU(1408) + QK-Norm (`lr=3e-4`) | `3.5814` | `-0.1195` | 35.9 |
| 5 | `a1_lr_6e-4` | `lr=6e-4` (vanilla GPT-2) | `3.6028` | `-0.0981` | 36.7 |
| 6 | `b2_rope` | `use_rope=True` | `3.6108` | `-0.0901` | 37.0 |
| 7 | `a3_beta2_0999` | `beta2=0.999` | `3.6372` | `-0.0637` | 38.0 |
| 8 | `b4_qk_norm` | `use_qk_norm=True` | `3.6438` | `-0.0571` | 38.2 |
| 9 | `b3_swiglu` | `use_swiglu=True, hidden_dim=1408` | `3.6780` | `-0.0229` | 39.6 |
| 10 | `a4_no_res_init` | `use_residual_init=False` | `3.7008` | `-0.0001` | 40.5 |
| 11 | `baseline` | Vanilla GPT-2 (`lr=3e-4`) | `3.7009` | `0.0000` | 40.5 |
| 12 | `b1_rmsnorm` | `use_rmsnorm=True` | `3.7029` | `+0.0020` | 40.6 |
| 13 | `a3_no_warmup` | `warmup_steps=0` | `3.7056` | `+0.0047` | 40.7 |
| 14 | `a2_wd_0` | `weight_decay=0.0` | `3.7099` | `+0.0090` | 40.9 |

### Key Takeaways
1. **Learning rate is the #1 lever:** Tuning LR alone (`3e-4 → 2e-3`) on vanilla GPT-2 gave **`-0.162` nats** — larger than the entire modern architecture overhaul at `3e-4` (`-0.120`).
2. **Architecture ranking (iso-param, iso-token):** **RoPE (`-0.090`) > QK-Norm (`-0.057`) > SwiGLU (`-0.023`) > RMSNorm (`~0`, speed win)**. All 4 stack cleanly (`-0.120` at `3e-4`, **`-0.213` at `1e-3`** → ~20% lower perplexity!).
3. **`beta2=0.999` beat `0.95` by `-0.064` at `65k` batch / `3e-4` LR:** With smaller batches and noisier per-step gradients, a longer second-moment averaging window smooths updates better (`0.95` mainly helps at large batches / high LRs).
4. **Weight decay (`0.1` vs `0.0`)** improved 1-epoch `val_loss` by `-0.009` even at low LR.
5. **Warmup & residual init** had minimal effect at shallow `8L` + conservative `3e-4` (expected to matter far more at higher LRs or deeper models).

### Decision (Ratchet to `baseline_v2.yaml`)
* **Promoted** `RMSNorm + RoPE + SwiGLU(1408) + QK-Norm` + `lr=1e-3` into [experiments/baseline_v2.yaml](experiments/baseline_v2.yaml) as our new baseline for future rounds.

---

## Round 2 — $\mu$P vs. Standard Parameterization (Zero-Shot LR Transfer)

* **Date:** 2026-12-20
* **Setup:** 6-layer Mini-Llama (`RMSNorm + RoPE + SwiGLU + QK-Norm`, fixed `head_dim=64`), 3,000 steps (~196M tokens), 3 widths (`d256, d512, d1024`) × 4 LRs (`5e-4, 1e-3, 2e-3, 4e-3`) = **24 runs** (`val_loss` @ step `2,750`).

### Standard Parameterization (`group: mup_sp`) — Exact $1 / d_{\text{model}}$ Drift
| Width | `5e-4` | `1e-3` | `2e-3` | `4e-3` | **Optimal LR** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`sp_d256`** ($1\times$) | `4.4542` | `4.2541` | `4.1737` | **`4.1516`** | **`4e-3`** |
| **`sp_d512`** ($2\times$) | `4.1189` | `3.9993` | **`3.9795`** | `4.0310` | **`2e-3`** *(÷2)* |
| **`sp_d1024`** ($4\times$) | `3.8288` | **`3.8045`** | `3.8332` | `3.8751` | **`1e-3`** *(÷4)* |

### $\mu$P (`group: mup_transfer`, `mup_base_width=256`) — Locked Across 4× Width
| Width | `5e-4` | `1e-3` | `2e-3` | `4e-3` | **Optimal LR** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mup_d256`** ($m=1$) | `4.8219` | `4.5128` | `4.2956` | **`4.1886`** | **`4e-3`** |
| **`mup_d512`** ($m=2$) | `4.6782` | `4.3344` | `4.1075` | **`4.0110`** | **`4e-3`** |
| **`mup_d1024`** ($m=4$) | `4.5214` | `4.1277` | `3.9139` | **`3.8393`** | **`4e-3`** |

### Key Takeaways
1. **Textbook SP failure:** Optimal LR shifted left by an exact factor of 2 every time width doubled (`4e-3 → 2e-3 → 1e-3`). Transferring `sp_d256`'s optimal `4e-3` to `sp_d1024` cost **`+0.071` nats**.
2. **Textbook $\mu$P alignment:** All 3 widths stayed vertically aligned at `4e-3` across a 4× width jump.
3. **Caught `1/Dh` + QK-Norm damping:** Raw `1/64` attention scaling damped QK-Norm logits by 8× vs. `1/sqrt(64) = 1/8`, causing a uniform `+0.035` offset at `4e-3` (larger at low LRs because `q_gamma/k_gamma` couldn't grow to `2.83` fast enough). **Fix applied:** `scale = 8.0 / Dh` in [model.py](model.py) preserves `1/Dh` $\mu$P scaling with zero damping at `Dh=64`.

### Decision (Round 3 — Chinchilla IsoFLOP Scaling)
* Use fixed $\mu$P (`scale = 8.0 / Dh`, `base_lr = 4e-3`) across 3 IsoFLOP compute budgets ($C_1=3\times10^{16}$, $C_2=10^{17}$, $C_3=3\times10^{17}$) × 4 model sizes = **12 runs** via [slurm/launch_chinchilla.sh](slurm/launch_chinchilla.sh).

---

## Round 3 — Empirical Chinchilla IsoFLOP Scaling Laws

* **Date:** 2026-12-20
* **Setup:** Mini-Llama + fixed $\mu$P (`scale = 8.0 / Dh`, `lr = 4e-3`), `65,536` tok/step, full cosine decay across 3 compute budgets $C = 6 \cdot N_{\text{non-emb}} \cdot D$ (12 runs; `c3_n85m` & `c3_n134m` ran multi-node 2×2 V100 at 80%×4 GPU utilization).

### Measured IsoFLOP Results

| Budget $C$ | `n11m` (10.6M) | `n25m` (25.7M) | `n50m` (49.6M) | `n85m` (85.0M) | `n134m` (136.5M) | Fitted $N^*$ | Fitted $D^*$ | $D^*/N^*$ | Fitted $L^*$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$C_1 = 3\times10^{16}$** | **`3.7800`** | `3.9422` | `4.2041` | `5.1583` | — | `8.6M` | `584M` | `68.2` | `3.7735` |
| **$C_2 = 1\times10^{17}$** | `3.6662` | **`3.6086`** | `3.6727` | `3.8528` | — | `22.0M` | `756M` | `34.3` | `3.5949` |
| **$C_3 = 3\times10^{17}$** | — | `3.4905` | **`3.4239`** | `3.4387` | `3.5014` | `57.4M` | `871M` | `15.2` | `3.4220` |

### Power-Law Fit ([fit_scaling_law.py](fit_scaling_law.py))
* $N^*(C) \propto C^{0.83}$ (using `N_non_emb`; steeper than Chinchilla's `0.50` because at 11M–25M scale our 50k vocab embeddings are 50–65% of total params and aren't charged in $6 N_{\text{non-emb}} D$).
* $L^*(C) = 1.69 + 43.71 \cdot C^{-0.0802}$ (all 3 budgets) / $1.69 + 56.51 \cdot C^{-0.0866}$ ($C_2, C_3$ interior valleys).
* **Out-of-sample prediction for $C_4 = 1 \times 10^{18}$ FLOPs (3.3× larger than $C_3$):**
  * **Predicted `val_loss`:** **`3.2665`** *(range `3.250 – 3.267`)*
  * **Measured `c4_n85m`** (`85.0M` non-emb, `1.97B` tokens, **`23.1` tok/param**): **`3.2681`** (**`+0.0016` nats = `0.05%` error!!**)
  * **Measured `c4_n134m`** (`136.5M` non-emb, `1.22B` tokens, `8.9` tok/param): **`3.2727`** (`+0.0062` nats = `0.19%` error)
  * **Takeaway:** Out-of-sample power-law prediction held to `0.05%`, and classic Chinchilla `~20:1` (`c4_n85m`) edged out `c4_n134m` once 50k vocab embeddings stopped dominating.

---

## Round 4 — Critical Batch Size Sweep (A100 `bfloat16`)

* **Date:** 2026-12-21
* **Setup:** `n25m` Mini-Llama + fixed $\mu$P (`51.5M` total / `25.7M` non-emb), `1× A100` (`bfloat16`, `~145k–154k tok/s`), fixed **`655.36M` tokens** per run across `32k → 512k` tokens/step (`group: critical_batch_size`).

| Batch Size | LR | Steps | `val_loss` @ 655M tok | $\Delta$ vs. `64k` | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `32k` | `2.8e-3` | `20,000` | `3.6652` | `+0.0667` | Slightly noisier / conservative LR |
| **`64k`** | **`4.0e-3`** | **`10,000`** | **`3.5985`** | **`0.0000`** | **Optimal sweet spot** (also matches V100 FP16 `3.6086`!) |
| `128k` | `5.6e-3` | `5,000` | `3.6102` | `+0.0117` | Right at $B_{\text{crit}}$ (2× parallelism for `+0.012`) |
| `256k` | `5.6e-3` / `8.0e-3` | `2,500` | `3.7529` / `3.7557` | `+0.1544` | **Past $B_{\text{crit}}$** — sharp cliff (invariant to LR!) |
| `512k` | `6.0e-3` / `1.1e-2` | `1,250` | `3.9731` / `4.0766` | `+0.3746` | Severely step-starved |

### Decision
* **Lock global batch size at `65,536` tokens/step** (or `131,072` when scaling across 4–8 GPUs) for all ~50M–200M experiments; never push to `256k+` at this scale.

---

## Round 5 — GQA (Grouped-Query Attention) & WSD (Warmup-Stable-Decay)

* **Date:** 2026-12-21
* **Setup:** `n25m` Mini-Llama + fixed $\mu$P (`655.36M` tokens = `10,000` steps @ `64k` batch, `lr=4e-3`, 1× A100 `bfloat16`), anchored against Round 4 `bs_64k_lr4.0e-3` (MHA + Cosine, `val_loss = 3.5985`).

| Run | `kv_heads` (KV-cache) | Non-Emb | Schedule | `val_loss` @ 9,750 | $\Delta$ vs. MHA+Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bs_64k_lr4.0e-3` *(anchor)* | `8` (1×) | `25.7M` | Cosine | **`3.5985`** | `0.0000` |
| `r5_wsd_20pct` | `8` (1×) | `25.7M` | WSD (80/20 linear) | `3.6294` | `+0.0309` |
| `r5_gqa_kv2` | `2` (**4× smaller**) | `22.6M` (-12%) | Cosine | `3.6336` | `+0.0351` |
| `r5_mqa_kv1` | `1` (**8× smaller**) | `22.0M` (-14%) | Cosine | `3.6466` | `+0.0481` |
| `r5_gqa_kv2_wsd` | `2` (**4× smaller**) | `22.6M` (-12%) | WSD (80/20 linear) | `3.6529` | `+0.0544` |

### Key Takeaways
1. **GQA (`kv=2`) vs. MQA (`kv=1`) vs. MHA (`kv=8`):** GQA gave **4× smaller KV-cache** and 12% fewer non-emb params for only `+0.035` (most of which is just the 12% param reduction — reinvesting those 3.1M params into MLP closes the gap). MQA (`kv=1`) degraded further (`+0.048`), confirming why Llama 3 / Gemma 2 choose GQA over MQA.
2. **WSD vs. Cosine:** Linear 80/20 WSD landed `+0.031` behind Cosine (partially because last eval ran at step `9,750`, before the final 250 steps of WSD's cooldown to `0.0`), while giving horizon-free training flexibility (`1 - sqrt` cooldown closes the remaining gap in practice).

---

## Flagship Scale-Up — 322M × 10B FineWeb-Edu Tokens (`T = 1024`)

* **Config:** [experiments/flagship_320m_v100.yaml](experiments/flagship_320m_v100.yaml) (`24L, 1024D, 16H, GQA kv=4, SwiGLU H=2816, seq_len=1024`, `322.1M` total / `270.6M` non-emb, `RMSNorm + RoPE + QK-Norm + fixed muP`)
* **Budget:** `38,000` steps × `262,144` tok/step = **`9.96B` tokens** ($1.62 \times 10^{19}$ FLOPs, ~37 tok/non-emb param)
* **Result:** Final **`val_loss = 2.8141`** (**PPL `16.7`**, down from `40.5` on Day-1 GPT-2), decoded at **`171.7 tok/s`** via fused `jax.lax.scan` static KV-cache on 1× V100.
* **Scaling-law note:** Beat the `T=512` scaling-law extrapolation (`2.916–2.949`) by ~`0.10` nats due to 2× longer context (`seq_len=1024`).

### Sample Generation Progression (Prompt: *"In physics, the law of conservation of energy states that"*)
* **Day-1 Vanilla GPT-2 (`51M`, `val_loss 3.70`):** *"when the universe has been divided into three groups, there is a single unit... The first group of galaxies to be shown is the LHC. This has been called the LHC..."*
* **Round 3 `c4_n85m` (`124M`, `val_loss 3.27`):** *"any mass can only exist in a state of constant conservation of energy that is in equilibrium with the rest of the universe... the universe is a closed system..."*
* **Flagship (`322M × 10B`, `val_loss 2.81`):** *"nothing is wasted or destroyed. You cannot create or destroy energy... It was found in a law called the Second Law of Thermodynamics... In physics, energy is measured in joules..."*

---

## Single-image LLaVA alignment ablations

The first sweep trained the 5.24M projector with SigLIP Base and the robotics-annealed 322M LLM frozen. Each run used seed 0, 32,768 training pairs from the same 50K subset, 2,048 warmup images, and 384 fixed validation examples every 2,048 images. Values below are final token-weighted caption validation losses from all 25 completed runs.

| Effective batch | 0.0001 | 0.0003 | 0.001 | 0.002 | 0.004 |
|---:|---:|---:|---:|---:|---:|
| 32 | 4.363 | 3.901 | 3.725 | 3.662 | **3.641** |
| 64 | 4.487 | 4.097 | 3.762 | 3.693 | **3.666** |
| 128 | 4.611 | 4.244 | 3.876 | 3.773 | **3.728** |
| 256 | 4.765 | 4.433 | 4.105 | 3.998 | **3.909** |
| 512 | 4.919 | 4.680 | 4.300 | **4.241** | 4.395 |

Batch 32 and peak LR 0.004 won at the edges of the grid. Doubling from 128 to 256 reduced updates to reach loss 3.971 from 128 to 104 (1.23×). The scaling estimate depends on the loss target and training budget.

### Follow-up grid

The default array tests batches 16, 32, 64 and 128 with peak rates 0.003, 0.004, 0.006, 0.008 and 0.012. The 0.004 trials at batches 32–128 repeat the first sweep with the same seed. Microbatch size is 32 except for batch 16, which uses 16. Both grids keep the same image budgets. Neither array has a user-defined concurrency limit.

```bash
mkdir -p logs
sbatch slurm/llava_sweep.sbatch "$CKPT"
# Optional replay of the original 25 trials
sbatch --array=0-24 slurm/llava_sweep.sbatch "$CKPT" original
```
