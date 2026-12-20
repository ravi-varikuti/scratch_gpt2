# Pretraining Experiments Lab Notebook

Running log of controlled ablations on Clemson Palmetto (`FineWeb-Edu`, `uint16` shards on `/scratch`, pure JAX SPMD).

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
* **Promoted** `RMSNorm + RoPE + SwiGLU(1408) + QK-Norm` + `lr=1e-3` into [experiments/baseline_v2.yaml](file:///home/ravi/my_llm/experiments/baseline_v2.yaml) as our new baseline for future rounds.
* **Next candidate rounds:**
  * **Round 2 (LR ceiling & $\beta_2$ on `v2`):** Test `lr = 2e-3, 3e-3, 5e-3` and `beta2 = 0.99` on `baseline_v2.yaml`.
  * **Round 3 (Scale-up / Chinchilla / $\mu$P):** Scale `baseline_v2` to `124M` (`12L, 768D, H=2048`) or run width-scaling LR transfer (`256 / 512 / 1024`).
