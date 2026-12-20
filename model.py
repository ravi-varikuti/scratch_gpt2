import math
import jax
import jax.numpy as jnp

from config import GPTConfig


# -----------------------
# Building blocks
# -----------------------
def layer_norm(x, gamma, beta, eps=1e-5):
    """
    LayerNorm computed in float32 for numerical stability under FP16/BF16,
    then cast back to the input activation dtype.
    """
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    mean = jnp.mean(x_f32, axis=-1, keepdims=True)
    var = jnp.var(x_f32, axis=-1, keepdims=True)
    x_hat = (x_f32 - mean) * jax.lax.rsqrt(var + eps)
    out = gamma.astype(jnp.float32) * x_hat + beta.astype(jnp.float32)
    return out.astype(orig_dtype)


def mlp(x, W1, b1, W2, b2):
    h = jax.nn.gelu(x @ W1 + b1, approximate=True)
    return h @ W2 + b2


# -----------------------
# Parameter initialization (always float32 master weights)
# -----------------------
def init_linear(key, in_dim, out_dim, scale=0.02):
    return (scale * jax.random.normal(key, (in_dim, out_dim), dtype=jnp.float32))


def init_block_params(key, cfg: GPTConfig):
    keys = jax.random.split(key, 6)
    # GPT-2 scales residual projections (Wo, W2) by 1 / sqrt(2 * n_layers)
    # so residual stream variance doesn't grow with depth at initialization.
    res_scale = 0.02 / math.sqrt(2.0 * cfg.n_layers) if cfg.use_residual_init else 0.02

    return {
        "Wq": init_linear(keys[0], cfg.d_model, cfg.d_model),
        "Wk": init_linear(keys[1], cfg.d_model, cfg.d_model),
        "Wv": init_linear(keys[2], cfg.d_model, cfg.d_model),
        "Wo": init_linear(keys[3], cfg.d_model, cfg.d_model, scale=res_scale),
        "W1": init_linear(keys[4], cfg.d_model, cfg.hidden_dim),
        "b1": jnp.zeros((cfg.hidden_dim,), dtype=jnp.float32),
        "W2": init_linear(keys[5], cfg.hidden_dim, cfg.d_model, scale=res_scale),
        "b2": jnp.zeros((cfg.d_model,), dtype=jnp.float32),
        "gamma1": jnp.ones((cfg.d_model,), dtype=jnp.float32),
        "beta1": jnp.zeros((cfg.d_model,), dtype=jnp.float32),
        "gamma2": jnp.ones((cfg.d_model,), dtype=jnp.float32),
        "beta2": jnp.zeros((cfg.d_model,), dtype=jnp.float32),
    }


def init_gpt_params(key, cfg: GPTConfig):
    keys = jax.random.split(key, cfg.n_layers + 2)
    tok_key, pos_key, block_keys = keys[0], keys[1], keys[2:]

    # vmap stacks `n_layers` identical blocks into a single dict whose leaves
    # have a leading `n_layers` axis, e.g. Wq: (n_layers, d_model, d_model).
    blocks = jax.vmap(lambda k: init_block_params(k, cfg))(block_keys)

    return {
        "tok_emb": init_linear(tok_key, cfg.vocab_size, cfg.d_model),  # (V, D)
        "pos_emb": init_linear(pos_key, cfg.seq_len, cfg.d_model),     # (T, D)
        "blocks": blocks,
        "final_gamma": jnp.ones((cfg.d_model,), dtype=jnp.float32),
        "final_beta": jnp.zeros((cfg.d_model,), dtype=jnp.float32),
    }


def count_params(params) -> int:
    return sum(x.size for x in jax.tree_util.tree_leaves(params))


# -----------------------
# Transformer forward
# -----------------------
def mha(x, p, cfg: GPTConfig):
    B, T, D = x.shape
    H = cfg.num_heads
    assert D % H == 0, f"d_model ({D}) must be divisible by num_heads ({H})"
    Dh = D // H

    Q = (x @ p["Wq"]).reshape(B, T, H, Dh).transpose(0, 2, 1, 3)  # (B, H, T, Dh)
    K = (x @ p["Wk"]).reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
    V = (x @ p["Wv"]).reshape(B, T, H, Dh).transpose(0, 2, 1, 3)

    # Attention logits & softmax in float32 to prevent FP16 overflow/underflow
    scale = 1.0 / math.sqrt(Dh)
    scores = jnp.einsum("bhtd,bhsd->bhts", Q.astype(jnp.float32), K.astype(jnp.float32)) * scale

    mask = jnp.tril(jnp.ones((T, T), dtype=bool))[None, None, :, :]
    scores = jnp.where(mask, scores, -jnp.inf)

    weights = jax.nn.softmax(scores, axis=-1).astype(x.dtype)
    context = jnp.einsum("bhts,bhsd->bhtd", weights, V)  # (B, H, T, Dh)

    context = context.transpose(0, 2, 1, 3).reshape(B, T, D)
    return context @ p["Wo"]


def transformer_block(x, p, cfg: GPTConfig):
    x1 = layer_norm(x, p["gamma1"], p["beta1"])
    x = x + mha(x1, p, cfg)

    x2 = layer_norm(x, p["gamma2"], p["beta2"])
    x = x + mlp(x2, p["W1"], p["b1"], p["W2"], p["b2"])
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
    # Cast parameters to compute_dtype on the fly; gradients automatically flow
    # back to the float32 master weights.
    p = jax.tree_util.tree_map(lambda arr: arr.astype(compute_dtype), params)

    B, T = idx.shape
    x = p["tok_emb"][idx] + p["pos_emb"][None, :T, :]  # (B, T, D)

    block_fn = transformer_block
    if cfg.use_remat:
        # Recompute block activations during backprop to save GPU memory
        block_fn = jax.checkpoint(block_fn, static_argnums=(2,))

    def scan_fn(carry_x, blk_params):
        return block_fn(carry_x, blk_params, cfg), None

    x, _ = jax.lax.scan(scan_fn, x, p["blocks"])

    x = layer_norm(x, p["final_gamma"], p["final_beta"])
    # Output projection in float32 so softmax cross-entropy is numerically stable
    logits = x.astype(jnp.float32) @ params["tok_emb"].T
    return logits


# -----------------------
# Local smoke test
# -----------------------
if __name__ == "__main__":
    for dtype in ("float32", "float16"):
        cfg = GPTConfig(
            vocab_size=256,
            seq_len=32,
            d_model=128,
            hidden_dim=512,
            num_heads=4,
            n_layers=4,
            dtype=dtype,
            use_remat=(dtype == "float16"),
        )
        key = jax.random.PRNGKey(0)
        params = init_gpt_params(key, cfg)

        if dtype == "float32":
            print("Stacked block shapes:")
            for k, v in jax.tree_util.tree_map(jnp.shape, params["blocks"]).items():
                print(f"  {k:8s}: {v}")
            print(f"Total params: {count_params(params):,}")

        dummy_idx = jax.random.randint(key, (2, cfg.seq_len), 0, cfg.vocab_size)
        fwd_jit = jax.jit(gpt_forward, static_argnums=(2,))
        logits = fwd_jit(params, dummy_idx, cfg)

        assert logits.shape == (2, cfg.seq_len, cfg.vocab_size), logits.shape
        assert logits.dtype == jnp.float32, logits.dtype
        assert bool(jnp.isfinite(logits).all()), "Non-finite logits!"
        print(f"[{dtype}] OK | logits shape={logits.shape}, dtype={logits.dtype}")
