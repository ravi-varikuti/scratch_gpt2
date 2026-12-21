"""
Autoregressive text generation with static KV-caching in pure JAX.

Why static KV-cache?
XLA requires fixed array shapes inside `jax.jit`. Pre-allocating
`(n_layers, 1, kv_heads, max_len, head_dim)` and updating position `pos` via
`jax.lax.dynamic_update_slice` avoids recompilation and runs O(T) per token
instead of O(T^2).

Supports every model variant in this repo (GPT-2, Mini-Llama, muP, GQA/MQA).

Usage (on Palmetto):
  python generate.py \
    --config experiments/scaling/n85m.yaml \
    --ckpt /scratch/$USER/my_llm_ckpts/<c4_n85m_dir>/latest.pkl \
    --prompt "The theory of relativity states that" \
    --max_new_tokens 120 --temperature 0.8 --top_k 40

Local KV-cache equivalence self-test:
  python generate.py --self_test
"""
import argparse
import math
import pickle
import time

import jax
import jax.numpy as jnp
import tiktoken

from config import GPTConfig, load_experiment_yaml
from model import apply_norm, apply_rope, gelu_mlp, precompute_rope_freqs, rms_norm, swiglu_mlp


def init_kv_cache(cfg: GPTConfig, max_len: int):
    """Pre-allocates static KV-cache buffers of shape (L, 1, H_kv, max_len, Dh)."""
    head_dim = cfg.d_model // cfg.num_heads
    shape = (cfg.n_layers, 1, cfg.kv_heads, max_len, head_dim)
    return (
        jnp.zeros(shape, dtype=cfg.compute_dtype),
        jnp.zeros(shape, dtype=cfg.compute_dtype),
    )


def cached_decode_step(params, token_id, pos, k_cache, v_cache, rope_cos, rope_sin, cfg: GPTConfig):
    """
    Single-token forward pass updating KV-cache at index `pos`.

    Args:
        token_id: scalar int32 token id
        pos:      scalar int32 sequence position (0 <= pos < max_len)
        k_cache, v_cache: (L, 1, H_kv, max_len, Dh)
    Returns:
        logits: (vocab_size,) float32
        new_k_cache, new_v_cache
    """
    compute_dtype = cfg.compute_dtype
    p = jax.tree_util.tree_map(lambda arr: arr.astype(compute_dtype), params)

    H = cfg.num_heads
    H_kv = cfg.kv_heads
    Dh = cfg.d_model // H
    max_len = k_cache.shape[3]

    # Single token embedding: (1, 1, D)
    x = p["tok_emb"][token_id][None, None, :]
    if not cfg.use_rope:
        x = x + p["pos_emb"][pos][None, None, :]

    cos_pos = rope_cos[:, :, pos, :][:, :, None, :] if cfg.use_rope else None
    sin_pos = rope_sin[:, :, pos, :][:, :, None, :] if cfg.use_rope else None

    # Valid causal mask for single query at `pos`: attend only to keys <= pos
    key_positions = jnp.arange(max_len)[None, None, None, :]
    mask = key_positions <= pos  # (1, 1, 1, max_len)
    attn_scale = (8.0 / Dh) if cfg.use_mup else (1.0 / math.sqrt(Dh))

    def layer_fn(carry_x, layer_inputs):
        blk, k_layer, v_layer = layer_inputs
        x1 = apply_norm(carry_x, blk["gamma1"], blk.get("beta1"), cfg.use_rmsnorm)

        Q = (x1 @ blk["Wq"]).reshape(1, 1, H, Dh).transpose(0, 2, 1, 3)       # (1, H, 1, Dh)
        K_new = (x1 @ blk["Wk"]).reshape(1, 1, H_kv, Dh).transpose(0, 2, 1, 3) # (1, H_kv, 1, Dh)
        V_new = (x1 @ blk["Wv"]).reshape(1, 1, H_kv, Dh).transpose(0, 2, 1, 3)

        if cfg.use_qk_norm:
            Q = rms_norm(Q, blk["q_gamma"])
            K_new = rms_norm(K_new, blk["k_gamma"])

        if cfg.use_rope:
            Q = apply_rope(Q, cos_pos, sin_pos)
            K_new = apply_rope(K_new, cos_pos, sin_pos)

        # Write new K, V into static cache at index `pos`
        k_layer = jax.lax.dynamic_update_slice(k_layer, K_new, (0, 0, pos, 0))
        v_layer = jax.lax.dynamic_update_slice(v_layer, V_new, (0, 0, pos, 0))

        # GQA repeat across query groups if H_kv < H
        K_full = jnp.repeat(k_layer, H // H_kv, axis=1) if H_kv != H else k_layer
        V_full = jnp.repeat(v_layer, H // H_kv, axis=1) if H_kv != H else v_layer

        scores = jnp.einsum("bhtd,bhsd->bhts", Q.astype(jnp.float32), K_full.astype(jnp.float32)) * attn_scale
        scores = jnp.where(mask, scores, -jnp.inf)
        weights = jax.nn.softmax(scores, axis=-1).astype(x1.dtype)
        ctx = jnp.einsum("bhts,bhsd->bhtd", weights, V_full)
        ctx = ctx.transpose(0, 2, 1, 3).reshape(1, 1, cfg.d_model)
        carry_x = carry_x + ctx @ blk["Wo"]

        x2 = apply_norm(carry_x, blk["gamma2"], blk.get("beta2"), cfg.use_rmsnorm)
        carry_x = carry_x + (swiglu_mlp(x2, blk) if cfg.use_swiglu else gelu_mlp(x2, blk))
        return carry_x, (k_layer, v_layer)

    x, (new_k_cache, new_v_cache) = jax.lax.scan(
        layer_fn, x, (p["blocks"], k_cache, v_cache)
    )
    x = apply_norm(x, p["final_gamma"], p.get("final_beta"), cfg.use_rmsnorm)
    logits = (x[0, 0].astype(jnp.float32) @ params["tok_emb"].T) / cfg.mup_width_mult
    return logits, new_k_cache, new_v_cache


def sample_token(key, logits, temperature: float, top_k: int):
    if temperature <= 0.0:
        return jnp.argmax(logits).astype(jnp.int32)
    logits = logits / temperature
    if top_k > 0:
        top_vals, top_idx = jax.lax.top_k(logits, top_k)
        choice = jax.random.categorical(key, top_vals)
        return top_idx[choice].astype(jnp.int32)
    return jax.random.categorical(key, logits).astype(jnp.int32)


def generate(params, cfg: GPTConfig, prompt: str, max_new_tokens: int, temperature: float, top_k: int, seed: int):
    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]
    prompt_ids = enc.encode_ordinary(prompt)
    if not prompt_ids:
        prompt_ids = [eot]

    prompt_len = len(prompt_ids)
    n_gen = min(max_new_tokens, cfg.seq_len - prompt_len)
    max_len = prompt_len + n_gen

    k_cache, v_cache = init_kv_cache(cfg, max_len)
    if cfg.use_rope:
        rope_cos, rope_sin = precompute_rope_freqs(max_len, cfg.d_model // cfg.num_heads, cfg.rope_theta)
    else:
        rope_cos = rope_sin = None

    # 1. Prefill prompt inside a single jitted lax.scan (zero Python loop sync!)
    @jax.jit
    def prefill_fn(p, ids_arr, kc, vc):
        def body(carry, item):
            _, kc_c, vc_c = carry
            pos, tid = item
            logits, kc_c, vc_c = cached_decode_step(p, tid, pos, kc_c, vc_c, rope_cos, rope_sin, cfg)
            return (logits, kc_c, vc_c), None

        init_logits = jnp.zeros((cfg.vocab_size,), dtype=jnp.float32)
        (last_logits, kc, vc), _ = jax.lax.scan(
            body, (init_logits, kc, vc), (jnp.arange(prompt_len, dtype=jnp.int32), ids_arr)
        )
        return last_logits, kc, vc

    # 2. Full autoregressive decode inside ONE jitted lax.scan (zero GPU->CPU sync!)
    @jax.jit
    def decode_fn(p, first_logits, kc, vc, key):
        def body(carry, pos):
            logits, kc_c, vc_c, k = carry
            k, subk = jax.random.split(k)
            next_tok = sample_token(subk, logits, temperature, top_k)
            next_logits, kc_c, vc_c = cached_decode_step(p, next_tok, pos, kc_c, vc_c, rope_cos, rope_sin, cfg)
            return (next_logits, kc_c, vc_c, k), next_tok

        positions = jnp.arange(prompt_len, prompt_len + n_gen, dtype=jnp.int32)
        _, gen_tokens = jax.lax.scan(body, (first_logits, kc, vc, key), positions)
        return gen_tokens

    ids_arr = jnp.array(prompt_ids, dtype=jnp.int32)
    last_logits, k_cache, v_cache = prefill_fn(params, ids_arr, k_cache, v_cache)
    last_logits.block_until_ready()

    # Warm up XLA compilation once, then time pure on-GPU decode throughput
    key = jax.random.PRNGKey(seed)
    gen_tokens = decode_fn(params, last_logits, k_cache, v_cache, key)
    gen_tokens.block_until_ready()

    t0 = time.perf_counter()
    gen_tokens = decode_fn(params, last_logits, k_cache, v_cache, key)
    gen_tokens.block_until_ready()
    dt = time.perf_counter() - t0

    tok_list = [int(t) for t in gen_tokens]
    if eot in tok_list:
        tok_list = tok_list[: tok_list.index(eot) + 1]
    text = enc.decode(prompt_ids + tok_list)
    return text, n_gen, dt


def run_self_test():
    """Verifies KV-cached decode produces identical logits to full `gpt_forward`."""
    from model import gpt_forward, init_gpt_params

    # Disable TF32 rounding during self-test so float32 matmuls match to ~1e-5
    jax.config.update("jax_default_matmul_precision", "highest")

    for name, overrides in [
        ("vanilla_gpt2", dict(use_rmsnorm=False, use_rope=False, use_swiglu=False, use_qk_norm=False, use_mup=False)),
        ("mini_llama_mup_gqa", dict(use_rmsnorm=True, use_rope=True, use_swiglu=True, use_qk_norm=True, use_mup=True, num_kv_heads=2, hidden_dim=352)),
    ]:
        cfg = GPTConfig(
            vocab_size=256,
            seq_len=32,
            d_model=128,
            hidden_dim=overrides.pop("hidden_dim", 512),
            num_heads=4,
            n_layers=3,
            dtype="float32",
            mup_base_width=64,
            **overrides,
        )
        key = jax.random.PRNGKey(42)
        params = init_gpt_params(key, cfg)
        ids = jax.random.randint(key, (1, 10), 0, cfg.vocab_size)

        ref_logits = gpt_forward(params, ids, cfg)[0]  # (10, V)

        k_cache, v_cache = init_kv_cache(cfg, 16)
        rope_cos, rope_sin = (
            precompute_rope_freqs(16, cfg.d_model // cfg.num_heads, cfg.rope_theta)
            if cfg.use_rope
            else (None, None)
        )
        step_jit = jax.jit(
            lambda p, tok, pos, kc, vc: cached_decode_step(p, tok, pos, kc, vc, rope_cos, rope_sin, cfg)
        )

        max_err = 0.0
        for pos in range(10):
            logits, k_cache, v_cache = step_jit(
                params, ids[0, pos], jnp.array(pos, dtype=jnp.int32), k_cache, v_cache
            )
            err = float(jnp.max(jnp.abs(logits - ref_logits[pos])))
            max_err = max(max_err, err)

        assert max_err < 1e-4, f"KV-cache mismatch in {name}: max_err={max_err}"
        print(f"[self_test:{name:20s}] OK | max_abs_diff vs full gpt_forward = {max_err:.2e}")


def main():
    p = argparse.ArgumentParser(description="KV-cached JAX GPT text generator")
    p.add_argument("--self_test", action="store_true", help="Verify KV-cache matches full gpt_forward")
    p.add_argument("--config", type=str, default=None, help="Path to experiment YAML (e.g. experiments/scaling/n85m.yaml)")
    p.add_argument("--ckpt", type=str, default=None, help="Path to checkpoint latest.pkl")
    p.add_argument("--prompt", type=str, default="The theory of relativity states that")
    p.add_argument("--max_new_tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None)
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    assert args.config and args.ckpt, "Provide both --config and --ckpt (or --self_test)."
    exp = load_experiment_yaml(args.config)
    model_kwargs = dict(exp.get("model", {}))
    if args.dtype is not None:
        model_kwargs["dtype"] = args.dtype
    cfg = GPTConfig(**model_kwargs)

    with open(args.ckpt, "rb") as f:
        ckpt = pickle.load(f)
    params = jax.tree_util.tree_map(jnp.asarray, ckpt["params"])
    print(f"Loaded {args.ckpt} (step {ckpt.get('step', '?')}) | dtype={cfg.dtype}\n")

    text, n_toks, dt = generate(params, cfg, args.prompt, args.max_new_tokens, args.temperature, args.top_k, args.seed)
    print("=" * 72)
    print(text)
    print("=" * 72)
    print(f"Generated {n_toks} tokens in {dt:.2f}s ({n_toks / max(dt, 1e-6):.1f} tok/s)")


if __name__ == "__main__":
    main()
