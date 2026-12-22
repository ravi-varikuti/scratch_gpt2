"""
Standalone micro-benchmark for constrained-hardware JAX tricks (V100 / A100).
Tests forward + backward latency (ms) and peak GPU memory (GB) using dummy tensors,
without touching `model.py` or `train.py`.

Benchmarks:
  1. Baseline:        einsum attention + full block remat (current V100 flagship)
  2. Selective Remat: jax.checkpoint_policies.dots_with_no_batch_dims_saveable
  3. Fused Matmuls:   fused W_qkv + fused W_gate_up + selective remat
  4. Tiled Attention: pure-JAX online-softmax FlashAttention via lax.scan (V100-compatible!)
  5. Chunked CE Loss: full (B, T, 50304) float32 logits vs. chunked lax.scan cross-entropy

Usage:
  # Local quick check (smaller size):
  python bench_tricks.py --small

  # Full 320M flagship scale on 1x V100 32GB or 1x A100 80GB:
  python bench_tricks.py
"""
import argparse
import math
import time

import jax
import jax.numpy as jnp
import optax


def rms_norm(x, gamma, eps=1e-5):
    orig = x.dtype
    xf = x.astype(jnp.float32)
    return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps) * gamma.astype(jnp.float32)).astype(orig)


def einsum_causal_attn(Q, K, V, scale):
    """Standard O(T^2) attention materializing (B, H, T, T) in HBM."""
    B, H, T, Dh = Q.shape
    H_kv = K.shape[1]
    if H_kv != H:
        K = jnp.repeat(K, H // H_kv, axis=1)
        V = jnp.repeat(V, H // H_kv, axis=1)
    scores = jnp.einsum("bhtd,bhsd->bhts", Q.astype(jnp.float32), K.astype(jnp.float32)) * scale
    mask = jnp.tril(jnp.ones((T, T), dtype=bool))[None, None, :, :]
    scores = jnp.where(mask, scores, -jnp.inf)
    weights = jax.nn.softmax(scores, axis=-1).astype(Q.dtype)
    return jnp.einsum("bhts,bhsd->bhtd", weights, V)


def tiled_causal_attn(Q, K, V, scale, block_size=128):
    """
    Pure-JAX O(T)-memory FlashAttention (Rabe & Staats 2021) using online softmax
    inside `jax.lax.scan`. Works on V100 (SM70) without cuDNN FlashAttention!
    """
    B, H, T, Dh = Q.shape
    H_kv = K.shape[1]
    assert T % block_size == 0
    if H_kv != H:
        K = jnp.repeat(K, H // H_kv, axis=1)
        V = jnp.repeat(V, H // H_kv, axis=1)

    n_blocks = T // block_size
    Q_blocks = Q.reshape(B, H, n_blocks, block_size, Dh).transpose(2, 0, 1, 3, 4)  # (N, B, H, blk, Dh)
    K_blocks = K.reshape(B, H, n_blocks, block_size, Dh).transpose(2, 0, 1, 3, 4)
    V_blocks = V.reshape(B, H, n_blocks, block_size, Dh).transpose(2, 0, 1, 3, 4)

    q_offsets = jnp.arange(n_blocks) * block_size
    k_offsets = jnp.arange(n_blocks) * block_size
    intra = jnp.arange(block_size)

    def query_block_fn(q_idx, q_blk):
        q_pos = q_offsets[q_idx] + intra[:, None]  # (blk, 1)

        def kv_scan_fn(carry, kv_item):
            acc, m_prev, l_prev = carry
            k_idx, k_blk, v_blk = kv_item
            k_pos = k_offsets[k_idx] + intra[None, :]  # (1, blk)

            scores = jnp.einsum("bhtd,bhsd->bhts", q_blk.astype(jnp.float32), k_blk.astype(jnp.float32)) * scale
            scores = jnp.where(k_pos[None, None, :, :] <= q_pos[None, None, :, :], scores, -1e9)

            blk_max = jnp.max(scores, axis=-1, keepdims=True)
            m_new = jnp.maximum(m_prev, blk_max)
            exp_prev = jnp.exp(m_prev - m_new)
            exp_scores = jnp.exp(scores - m_new)

            l_new = l_prev * exp_prev + jnp.sum(exp_scores, axis=-1, keepdims=True)
            acc_new = acc * exp_prev + jnp.einsum("bhts,bhsd->bhtd", exp_scores, v_blk.astype(jnp.float32))
            return (acc_new, m_new, l_new), None

        init_acc = jnp.zeros((B, H, block_size, Dh), dtype=jnp.float32)
        init_m = jnp.full((B, H, block_size, 1), -1e9, dtype=jnp.float32)
        init_l = jnp.zeros((B, H, block_size, 1), dtype=jnp.float32)
        (acc, _, l_sum), _ = jax.lax.scan(
            kv_scan_fn, (init_acc, init_m, init_l), (jnp.arange(n_blocks), K_blocks, V_blocks)
        )
        return (acc / jnp.maximum(l_sum, 1e-6)).astype(Q.dtype)

    out_blocks = jax.vmap(query_block_fn)(jnp.arange(n_blocks), Q_blocks)  # (N, B, H, blk, Dh)
    return out_blocks.transpose(1, 2, 0, 3, 4).reshape(B, H, T, Dh)


def cudnn_flash_attn(Q, K, V, scale):
    """Native cuDNN FlashAttention (A100/H100/H200 BF16/FP16, native GQA!)."""
    q_bthd = Q.transpose(0, 2, 1, 3)
    k_bshd = K.transpose(0, 2, 1, 3)
    v_bshd = V.transpose(0, 2, 1, 3)
    return jax.nn.dot_product_attention(
        q_bthd, k_bshd, v_bshd, scale=scale, is_causal=True, implementation="cudnn"
    ).transpose(0, 2, 1, 3)


def time_fn(fn, args, warmup=3, iters=10):
    # Compile + warmup
    for _ in range(warmup):
        out = fn(*args)
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), out)
    dt = (time.perf_counter() - t0) / iters
    return dt * 1000.0  # ms


def bench_transformer_blocks(B, T, D, H, H_kv, FF, L, dtype, include_flash=False):
    Dh = D // H
    kv_dim = H_kv * Dh
    scale = 1.0 / math.sqrt(Dh)
    key = jax.random.PRNGKey(0)

    x0 = jax.random.normal(key, (B, T, D), dtype=dtype)

    def init_separate(k):
        ks = jax.random.split(k, 7)
        return {
            "Wq": 0.02 * jax.random.normal(ks[0], (D, D), dtype=jnp.float32),
            "Wk": 0.02 * jax.random.normal(ks[1], (D, kv_dim), dtype=jnp.float32),
            "Wv": 0.02 * jax.random.normal(ks[2], (D, kv_dim), dtype=jnp.float32),
            "Wo": 0.02 * jax.random.normal(ks[3], (D, D), dtype=jnp.float32),
            "W_gate": 0.02 * jax.random.normal(ks[4], (D, FF), dtype=jnp.float32),
            "W_up": 0.02 * jax.random.normal(ks[5], (D, FF), dtype=jnp.float32),
            "W_down": 0.02 * jax.random.normal(ks[6], (FF, D), dtype=jnp.float32),
            "g1": jnp.ones((D,), dtype=jnp.float32),
            "g2": jnp.ones((D,), dtype=jnp.float32),
        }

    def init_fused(k):
        ks = jax.random.split(k, 4)
        return {
            "W_qkv": 0.02 * jax.random.normal(ks[0], (D, D + 2 * kv_dim), dtype=jnp.float32),
            "Wo": 0.02 * jax.random.normal(ks[1], (D, D), dtype=jnp.float32),
            "W_gu": 0.02 * jax.random.normal(ks[2], (D, 2 * FF), dtype=jnp.float32),
            "W_down": 0.02 * jax.random.normal(ks[3], (FF, D), dtype=jnp.float32),
            "g1": jnp.ones((D,), dtype=jnp.float32),
            "g2": jnp.ones((D,), dtype=jnp.float32),
        }

    p_sep = jax.vmap(init_separate)(jax.random.split(key, L))
    p_fus = jax.vmap(init_fused)(jax.random.split(key, L))

    def make_loss_and_grad(fused: bool, remat_mode: str, attn_mode: str):
        attn_fn = {
            "einsum": einsum_causal_attn,
            "tiled": tiled_causal_attn,
            "flash": cudnn_flash_attn,
        }[attn_mode]

        def block(x, p):
            x1 = rms_norm(x, p["g1"])
            if fused:
                qkv = x1 @ p["W_qkv"]
                Q = qkv[:, :, :D].reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
                K = qkv[:, :, D : D + kv_dim].reshape(B, T, H_kv, Dh).transpose(0, 2, 1, 3)
                V = qkv[:, :, D + kv_dim :].reshape(B, T, H_kv, Dh).transpose(0, 2, 1, 3)
            else:
                Q = (x1 @ p["Wq"]).reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
                K = (x1 @ p["Wk"]).reshape(B, T, H_kv, Dh).transpose(0, 2, 1, 3)
                V = (x1 @ p["Wv"]).reshape(B, T, H_kv, Dh).transpose(0, 2, 1, 3)

            ctx = attn_fn(Q, K, V, scale).transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + ctx @ p["Wo"]

            x2 = rms_norm(x, p["g2"])
            if fused:
                gu = x2 @ p["W_gu"]
                gate, up = jnp.split(gu, 2, axis=-1)
                x = x + (jax.nn.silu(gate) * up) @ p["W_down"]
            else:
                x = x + (jax.nn.silu(x2 @ p["W_gate"]) * (x2 @ p["W_up"])) @ p["W_down"]
            return x

        if remat_mode == "full":
            block = jax.checkpoint(block)
        elif remat_mode == "selective":
            block = jax.checkpoint(block, policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable)

        def loss_fn(params, x):
            p_cast = jax.tree_util.tree_map(lambda a: a.astype(dtype), params)
            out, _ = jax.lax.scan(lambda c, blk: (block(c, blk), None), x, p_cast)
            return jnp.mean(out.astype(jnp.float32) ** 2)

        return jax.jit(jax.value_and_grad(loss_fn))

    print(f"\n=== Transformer Stack Fwd+Bwd Benchmark (B={B}, T={T}, D={D}, H={H}, H_kv={H_kv}, FF={FF}, L={L}, {dtype}) ===")
    configs = [
        ("1. Baseline (einsum + full remat)",          False, "full",      "einsum", p_sep),
        ("2. Selective remat (save matmuls only)",     False, "selective", "einsum", p_sep),
        ("3. Fused QKV/GateUp + selective remat",      True,  "selective", "einsum", p_fus),
    ]
    if include_flash:
        configs.extend([
            ("4. cuDNN FlashAttn + selective remat",   True,  "selective", "flash",  p_fus),
            ("5. cuDNN FlashAttn + NO remat (80GB!)",  True,  "none",      "flash",  p_fus),
        ])
    else:
        configs.append(
            ("4. Pure-JAX Tiled Attn + selective remat", True, "selective", "tiled", p_fus)
        )
    base_ms = None
    for label, fused, rmode, amode, params in configs:
        fn = make_loss_and_grad(fused, rmode, amode)
        ms = time_fn(fn, (params, x0))
        if base_ms is None:
            base_ms = ms
        speedup = base_ms / ms
        tok_s = (B * T) / (ms / 1000.0)
        print(f"  {label:44s} | {ms:7.2f} ms | {tok_s:10,.0f} tok/s | {speedup:.2f}x")


def bench_chunked_ce(B, T, D, V=50304, chunk_size=2048, dtype=jnp.float16):
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (B, T, D), dtype=dtype)
    w = (0.02 * jax.random.normal(key, (V, D), dtype=jnp.float32))
    y = jax.random.randint(key, (B, T), 0, V)

    def full_ce(w_, x_, y_):
        logits = x_.astype(jnp.float32) @ w_.T
        return optax.softmax_cross_entropy_with_integer_labels(logits, y_).mean()

    def chunked_ce(w_, x_, y_):
        N = B * T
        assert N % chunk_size == 0
        x_chunks = x_.reshape(N // chunk_size, chunk_size, D)
        y_chunks = y_.reshape(N // chunk_size, chunk_size)

        @jax.checkpoint
        def step_ce(xc, yc):
            logits = xc.astype(jnp.float32) @ w_.T
            return optax.softmax_cross_entropy_with_integer_labels(logits, yc).sum()

        total, _ = jax.lax.scan(lambda acc, xy: (acc + step_ce(xy[0], xy[1]), None), 0.0, (x_chunks, y_chunks))
        return total / N

    fn_full = jax.jit(jax.value_and_grad(full_ce, argnums=(0, 1)))
    fn_chunk = jax.jit(jax.value_and_grad(chunked_ce, argnums=(0, 1)))

    # Verify numerical equivalence first
    l1, _ = fn_full(w, x, y)
    l2, _ = fn_chunk(w, x, y)
    diff = abs(float(l1) - float(l2))

    ms_full = time_fn(fn_full, (w, x, y))
    ms_chunk = time_fn(fn_chunk, (w, x, y))
    full_gb = (B * T * V * 4 * 2) / 1e9  # logits + dlogits in float32
    chunk_gb = (chunk_size * V * 4 * 2) / 1e9

    print(f"\n=== Output Head + Cross-Entropy Benchmark (B={B}, T={T}, D={D}, V={V}, diff={diff:.2e}) ===")
    print(f"  Full FP32 logits    | {ms_full:7.2f} ms | ~{full_gb:.2f} GB peak logits VRAM")
    print(f"  Chunked CE ({chunk_size:4d})  | {ms_chunk:7.2f} ms | ~{chunk_gb:.2f} GB peak logits VRAM ({full_gb/chunk_gb:.0f}x less VRAM!)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--small", action="store_true", help="Smaller dimensions for local GPU testing")
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    p.add_argument("--flash", action="store_true", help="Benchmark cuDNN FlashAttention (A100/H100/H200)")
    args = p.parse_args()

    dt = jnp.bfloat16 if args.dtype == "bfloat16" else jnp.float16
    print("Device:", jax.devices()[0])
    if args.small:
        bench_transformer_blocks(B=4, T=512, D=512, H=8, H_kv=2, FF=1408, L=8, dtype=dt, include_flash=args.flash)
        bench_chunked_ce(B=4, T=512, D=512, chunk_size=512, dtype=dt)
    else:
        # Exact flagship_320m per-GPU dimensions (1x V100 32GB or 1x A100 80GB)
        bench_transformer_blocks(B=8, T=1024, D=1024, H=16, H_kv=4, FF=2816, L=24, dtype=dt, include_flash=args.flash)
        bench_chunked_ce(B=8, T=1024, D=1024, chunk_size=2048, dtype=dt)


if __name__ == "__main__":
    main()
