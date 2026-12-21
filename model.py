import math
import jax
import jax.numpy as jnp

from config import GPTConfig


# -----------------------
# Normalization (always float32 internally for FP16/BF16 stability)
# -----------------------
def layer_norm(x, gamma, beta, eps=1e-5):
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    mean = jnp.mean(x_f32, axis=-1, keepdims=True)
    var = jnp.var(x_f32, axis=-1, keepdims=True)
    x_hat = (x_f32 - mean) * jax.lax.rsqrt(var + eps)
    out = gamma.astype(jnp.float32) * x_hat + beta.astype(jnp.float32)
    return out.astype(orig_dtype)


def rms_norm(x, gamma, eps=1e-5):
    """RMSNorm: skips mean subtraction & beta bias — simpler and faster than LayerNorm."""
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    out = x_f32 * rms * gamma.astype(jnp.float32)
    return out.astype(orig_dtype)


def apply_norm(x, gamma, beta, use_rmsnorm: bool):
    if use_rmsnorm:
        return rms_norm(x, gamma)
    return layer_norm(x, gamma, beta)


# -----------------------
# RoPE (Rotary Position Embeddings)
# -----------------------
def precompute_rope_freqs(seq_len: int, head_dim: int, theta: float = 10000.0):
    """
    Precomputes (cos, sin) tables of shape (1, 1, T, Dh // 2) in float32.
    """
    assert head_dim % 2 == 0, f"head_dim ({head_dim}) must be even for RoPE"
    freqs = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    positions = jnp.arange(seq_len, dtype=jnp.float32)
    angles = jnp.outer(positions, freqs)  # (T, Dh // 2)
    cos = jnp.cos(angles)[None, None, :, :]
    sin = jnp.sin(angles)[None, None, :, :]
    return cos, sin


def apply_rope(x, cos, sin):
    """
    Rotates pairs of dimensions in Q or K of shape (B, H, T, Dh).
    Computed in float32 to preserve angle precision under FP16.
    """
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    x1, x2 = jnp.split(x_f32, 2, axis=-1)
    rotated = jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return rotated.astype(orig_dtype)


# -----------------------
# MLP variants
# -----------------------
def gelu_mlp(x, p):
    h = jax.nn.gelu(x @ p["W1"] + p["b1"], approximate=True)
    return h @ p["W2"] + p["b2"]


def swiglu_mlp(x, p):
    """SwiGLU gated MLP (no bias): (SiLU(x W_gate) * (x W_up)) W_down."""
    h = jax.nn.silu(x @ p["W_gate"]) * (x @ p["W_up"])
    return h @ p["W_down"]


# -----------------------
# Parameter initialization (always float32 master weights)
# -----------------------
def init_linear(key, in_dim, out_dim, scale=0.02):
    return scale * jax.random.normal(key, (in_dim, out_dim), dtype=jnp.float32)


def init_block_params(key, cfg: GPTConfig):
    keys = jax.random.split(key, 7)
    # Under muP, hidden matrix init std scales as 1 / sqrt(width_mult)
    base_scale = 0.02 / math.sqrt(cfg.mup_width_mult)
    res_scale = base_scale / math.sqrt(2.0 * cfg.n_layers) if cfg.use_residual_init else base_scale
    head_dim = cfg.d_model // cfg.num_heads
    kv_dim = cfg.kv_heads * head_dim

    block = {
        "Wq": init_linear(keys[0], cfg.d_model, cfg.d_model, scale=base_scale),
        "Wk": init_linear(keys[1], cfg.d_model, kv_dim, scale=base_scale),
        "Wv": init_linear(keys[2], cfg.d_model, kv_dim, scale=base_scale),
        "Wo": init_linear(keys[3], cfg.d_model, cfg.d_model, scale=res_scale),
        "gamma1": jnp.ones((cfg.d_model,), dtype=jnp.float32),
        "gamma2": jnp.ones((cfg.d_model,), dtype=jnp.float32),
    }

    if not cfg.use_rmsnorm:
        block["beta1"] = jnp.zeros((cfg.d_model,), dtype=jnp.float32)
        block["beta2"] = jnp.zeros((cfg.d_model,), dtype=jnp.float32)

    if cfg.use_qk_norm:
        block["q_gamma"] = jnp.ones((head_dim,), dtype=jnp.float32)
        block["k_gamma"] = jnp.ones((head_dim,), dtype=jnp.float32)

    if cfg.use_swiglu:
        block["W_gate"] = init_linear(keys[4], cfg.d_model, cfg.hidden_dim, scale=base_scale)
        block["W_up"] = init_linear(keys[5], cfg.d_model, cfg.hidden_dim, scale=base_scale)
        block["W_down"] = init_linear(keys[6], cfg.hidden_dim, cfg.d_model, scale=res_scale)
    else:
        block["W1"] = init_linear(keys[4], cfg.d_model, cfg.hidden_dim, scale=base_scale)
        block["b1"] = jnp.zeros((cfg.hidden_dim,), dtype=jnp.float32)
        block["W2"] = init_linear(keys[5], cfg.hidden_dim, cfg.d_model, scale=res_scale)
        block["b2"] = jnp.zeros((cfg.d_model,), dtype=jnp.float32)

    return block


def init_gpt_params(key, cfg: GPTConfig):
    keys = jax.random.split(key, cfg.n_layers + 2)
    tok_key, pos_key, block_keys = keys[0], keys[1], keys[2:]

    # vmap stacks `n_layers` identical blocks into a single dict whose leaves
    # have a leading `n_layers` axis, e.g. Wq: (n_layers, d_model, d_model).
    blocks = jax.vmap(lambda k: init_block_params(k, cfg))(block_keys)

    params = {
        "tok_emb": init_linear(tok_key, cfg.vocab_size, cfg.d_model),  # (V, D)
        "blocks": blocks,
        "final_gamma": jnp.ones((cfg.d_model,), dtype=jnp.float32),
    }
    if not cfg.use_rope:
        params["pos_emb"] = init_linear(pos_key, cfg.seq_len, cfg.d_model)  # (T, D)
    if not cfg.use_rmsnorm:
        params["final_beta"] = jnp.zeros((cfg.d_model,), dtype=jnp.float32)

    return params


def count_params(params) -> int:
    return sum(x.size for x in jax.tree_util.tree_leaves(params))


def count_non_emb_params(params) -> int:
    """Parameter count excluding token & position embeddings (standard for Chinchilla 6*N*D FLOPs)."""
    emb_params = params["tok_emb"].size + (params["pos_emb"].size if "pos_emb" in params else 0)
    return count_params(params) - emb_params


# -----------------------
# Transformer forward
# -----------------------
def mha(x, p, cfg: GPTConfig, rope_freqs=None):
    B, T, D = x.shape
    H = cfg.num_heads
    H_kv = cfg.kv_heads
    assert D % H == 0, f"d_model ({D}) must be divisible by num_heads ({H})"
    assert H % H_kv == 0, f"num_heads ({H}) must be divisible by num_kv_heads ({H_kv})"
    Dh = D // H

    Q = (x @ p["Wq"]).reshape(B, T, H, Dh).transpose(0, 2, 1, 3)       # (B, H, T, Dh)
    K = (x @ p["Wk"]).reshape(B, T, H_kv, Dh).transpose(0, 2, 1, 3)    # (B, H_kv, T, Dh)
    V = (x @ p["Wv"]).reshape(B, T, H_kv, Dh).transpose(0, 2, 1, 3)    # (B, H_kv, T, Dh)

    # Optional QK-Norm (applied before GQA repeat so we only norm H_kv heads)
    if cfg.use_qk_norm:
        Q = rms_norm(Q, p["q_gamma"])
        K = rms_norm(K, p["k_gamma"])

    # Optional RoPE (applied before GQA repeat)
    if cfg.use_rope:
        cos, sin = rope_freqs
        Q = apply_rope(Q, cos, sin)
        K = apply_rope(K, cos, sin)

    # Attention scale: under muP, scales as 1 / Dh (calibrated by 8.0 for Dh=64).
    scale = (8.0 / Dh) if cfg.use_mup else (1.0 / math.sqrt(Dh))

    if cfg.use_flash_attn:
        # cuDNN FlashAttention expects (B, T, H, Dh) and supports GQA natively without repeat!
        q_bthd = Q.transpose(0, 2, 1, 3)
        k_bshd = K.transpose(0, 2, 1, 3)
        v_bshd = V.transpose(0, 2, 1, 3)
        context = jax.nn.dot_product_attention(
            q_bthd, k_bshd, v_bshd,
            scale=scale,
            is_causal=True,
            implementation="cudnn",
        ).reshape(B, T, D)
        return context @ p["Wo"]

    # GQA / MQA: repeat K and V heads across query groups when H_kv < H
    if H_kv != H:
        group_size = H // H_kv
        K = jnp.repeat(K, group_size, axis=1)
        V = jnp.repeat(V, group_size, axis=1)

    # Standard einsum attention (float32 logits/softmax for V100 FP16 stability)
    scores = jnp.einsum("bhtd,bhsd->bhts", Q.astype(jnp.float32), K.astype(jnp.float32)) * scale

    mask = jnp.tril(jnp.ones((T, T), dtype=bool))[None, None, :, :]
    scores = jnp.where(mask, scores, -jnp.inf)

    weights = jax.nn.softmax(scores, axis=-1).astype(x.dtype)
    context = jnp.einsum("bhts,bhsd->bhtd", weights, V)  # (B, H, T, Dh)

    context = context.transpose(0, 2, 1, 3).reshape(B, T, D)
    return context @ p["Wo"]


def transformer_block(x, p, cfg: GPTConfig, rope_freqs=None):
    x1 = apply_norm(x, p["gamma1"], p.get("beta1"), cfg.use_rmsnorm)
    x = x + mha(x1, p, cfg, rope_freqs=rope_freqs)

    x2 = apply_norm(x, p["gamma2"], p.get("beta2"), cfg.use_rmsnorm)
    x = x + (swiglu_mlp(x2, p) if cfg.use_swiglu else gelu_mlp(x2, p))
    return x


def gpt_forward(params, idx, cfg: GPTConfig):
    """
    Args:
        params: float32 master weights pytree from `init_gpt_params`.
        idx:    (B, T) int32 token ids.
        cfg:    GPTConfig (passed as static arg under jit).
    Returns:
        logits: (B, T, V) float32 logits (always float32 for stable cross-entropy).
    """
    compute_dtype = cfg.compute_dtype
    p = jax.tree_util.tree_map(lambda arr: arr.astype(compute_dtype), params)

    B, T = idx.shape
    x = p["tok_emb"][idx]
    if not cfg.use_rope:
        x = x + p["pos_emb"][None, :T, :]

    rope_freqs = (
        precompute_rope_freqs(T, cfg.d_model // cfg.num_heads, cfg.rope_theta)
        if cfg.use_rope
        else None
    )

    block_fn = transformer_block
    if cfg.use_remat:
        block_fn = jax.checkpoint(block_fn, static_argnums=(2,))

    def scan_fn(carry_x, blk_params):
        return block_fn(carry_x, blk_params, cfg, rope_freqs), None

    x, _ = jax.lax.scan(scan_fn, x, p["blocks"])

    x = apply_norm(x, p["final_gamma"], p.get("final_beta"), cfg.use_rmsnorm)
    # Output projection in float32 so softmax cross-entropy is numerically stable.
    # Under muP, output logits are divided by width_mult so logits stay O(1) as width grows.
    logits = (x.astype(jnp.float32) @ params["tok_emb"].T) / cfg.mup_width_mult
    return logits


# -----------------------
# Local smoke test (verifies vanilla GPT-2 + all Suite B ablations)
# -----------------------
if __name__ == "__main__":
    variants = [
        ("vanilla_gpt2_fp32", dict(dtype="float32")),
        ("vanilla_gpt2_fp16", dict(dtype="float16")),
        ("rmsnorm", dict(dtype="float16", use_rmsnorm=True)),
        ("rope", dict(dtype="float16", use_rope=True)),
        ("swiglu", dict(dtype="float16", use_swiglu=True, hidden_dim=352)),  # ~8/3 * 128
        ("qk_norm", dict(dtype="float16", use_qk_norm=True)),
        (
            "mini_llama_all",
            dict(
                dtype="float16",
                use_rmsnorm=True,
                use_rope=True,
                use_swiglu=True,
                use_qk_norm=True,
                use_remat=True,
                hidden_dim=352,
            ),
        ),
    ]

    key = jax.random.PRNGKey(0)
    fwd_jit = jax.jit(gpt_forward, static_argnums=(2,))

    for name, overrides in variants:
        cfg = GPTConfig(
            vocab_size=256,
            seq_len=32,
            d_model=128,
            hidden_dim=overrides.pop("hidden_dim", 512),
            num_heads=4,
            n_layers=4,
            **overrides,
        )
        params = init_gpt_params(key, cfg)
        dummy_idx = jax.random.randint(key, (2, cfg.seq_len), 0, cfg.vocab_size)
        logits = fwd_jit(params, dummy_idx, cfg)
        assert logits.shape == (2, cfg.seq_len, cfg.vocab_size)
        assert logits.dtype == jnp.float32
        assert bool(jnp.isfinite(logits).all()), f"Non-finite logits in {name}"
        print(f"[{name:18s}] OK | params={count_params(params):,} | logits={logits.shape}")
