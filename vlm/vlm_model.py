"""
Pure-JAX Vision-Language Model: SigLIP + SwiGLU Vision Projector + Mini-Llama LLM.

How multimodal fusion works (LLaVA / PaliGemma style, zero changes to `model.py`):
  1. `vis_tokens = siglip_forward(params["vision"], images, vlm_cfg.vision)` -> (B, V, D_vis)
  2. `vis_emb    = project_vision(params["projector"], vis_tokens)`          -> (B, V, D_llm)
  3. `txt_emb    = llm_params["tok_emb"][input_ids]`                         -> (B, T, D_llm)
  4. `x          = jnp.concatenate([vis_emb, txt_emb], axis=1)`              -> (B, V + T, D_llm)
  5. Run the exact `transformer_block` + `lax.scan` + tied LM head from `model.py`!
  6. Compute cross-entropy loss ONLY on target answer tokens (`loss_mask == 1`),
     masking out all visual tokens and prompt tokens cleanly.

Stage freeze masking (via `optax.multi_transform`):
  - `stage="align"` (Stage 1): trains ONLY `projector` (SigLIP + LLM frozen)
  - `stage="sft"`   (Stage 2): trains `projector` + `llm` (SigLIP frozen unless `unfreeze_vision=True`)
"""
from dataclasses import dataclass
import math
import jax
import jax.numpy as jnp
import optax

from config import GPTConfig
from model import (
    apply_norm,
    init_gpt_params,
    init_linear,
    precompute_rope_freqs,
    rms_norm,
    transformer_block,
)
from vlm.siglip import SigLIPConfig, init_siglip_params, siglip_forward


@dataclass(frozen=True)
class VLMConfig:
    llm: GPTConfig
    vision: SigLIPConfig
    projector_hidden_dim: int | None = None  # Defaults to llm.d_model * 2

    @property
    def proj_hidden(self) -> int:
        return self.projector_hidden_dim if self.projector_hidden_dim is not None else (self.llm.d_model * 2)


def init_projector_params(key, vlm_cfg: VLMConfig) -> dict:
    """2-layer SwiGLU vision projector + pre-RMSNorm (maps vision_dim -> llm_d_model)."""
    k1, k2, k3 = jax.random.split(key, 3)
    d_in = vlm_cfg.vision.hidden_size
    d_mid = vlm_cfg.proj_hidden
    d_out = vlm_cfg.llm.d_model
    s_in = 1.0 / math.sqrt(d_in)
    s_out = 0.02 / math.sqrt(d_mid / 256.0)
    return {
        "in_gamma": jnp.ones((d_in,), dtype=jnp.float32),
        "W_gate": init_linear(k1, d_in, d_mid, scale=s_in),
        "W_up": init_linear(k2, d_in, d_mid, scale=s_in),
        "W_down": init_linear(k3, d_mid, d_out, scale=s_out),
        "out_gamma": jnp.ones((d_out,), dtype=jnp.float32),
    }


def init_vlm_params(key, vlm_cfg: VLMConfig, llm_params=None, vision_params=None) -> dict:
    """Assemble full VLM pytree: {'vision': ..., 'projector': ..., 'llm': ...}."""
    k_vis, k_proj, k_llm = jax.random.split(key, 3)
    return {
        "vision": vision_params if vision_params is not None else init_siglip_params(k_vis, vlm_cfg.vision),
        "projector": init_projector_params(k_proj, vlm_cfg),
        "llm": llm_params if llm_params is not None else init_gpt_params(k_llm, vlm_cfg.llm),
    }


def project_vision(proj_params: dict, vis_tokens: jnp.ndarray) -> jnp.ndarray:
    """SwiGLU vision projector: (B, V, D_vis) -> (B, V, D_llm)."""
    h = rms_norm(vis_tokens, proj_params["in_gamma"])
    h = jax.nn.silu(h @ proj_params["W_gate"]) * (h @ proj_params["W_up"])
    out = h @ proj_params["W_down"]
    return rms_norm(out, proj_params["out_gamma"])


def vlm_forward(
    params: dict,
    images: jnp.ndarray,
    input_ids: jnp.ndarray,
    vlm_cfg: VLMConfig,
    freeze_vision: bool = True,
) -> jnp.ndarray:
    """
    Forward pass returning text-position logits `(B, T_txt, vocab_size)` in float32.

    Args:
        params:        {'vision', 'projector', 'llm'} float32 master weights.
        images:        (B, H, W, 3) RGB images in [-1, 1].
        input_ids:     (B, T_txt) int32 text token IDs (prompt + answer).
        vlm_cfg:       VLMConfig (static under jit).
        freeze_vision: If True, wraps vision features in `stop_gradient` to save
                       massive activation memory during Stage 1 & frozen-ViT Stage 2!
    Returns:
        text_logits:   (B, T_txt, vocab_size) float32 logits aligned with `input_ids`.
    """
    llm_cfg = vlm_cfg.llm
    dt = llm_cfg.compute_dtype

    # 1. Encode image patches via SigLIP
    vis_tokens = siglip_forward(params["vision"], images, vlm_cfg.vision)  # (B, V, D_vis)
    if freeze_vision:
        vis_tokens = jax.lax.stop_gradient(vis_tokens)

    # 2. Project visual patches into LLM embedding space
    proj_p = jax.tree_util.tree_map(lambda a: a.astype(dt), params["projector"])
    vis_emb = project_vision(proj_p, vis_tokens.astype(dt))  # (B, V, D_llm)

    # 3. Embed text tokens and concatenate [visual | text]
    llm_p = jax.tree_util.tree_map(lambda a: a.astype(dt), params["llm"])
    txt_emb = llm_p["tok_emb"][input_ids]  # (B, T_txt, D_llm)
    x = jnp.concatenate([vis_emb, txt_emb], axis=1)  # (B, V + T_txt, D_llm)

    V = vis_emb.shape[1]
    T_total = x.shape[1]

    if not llm_cfg.use_rope:
        x = x + llm_p["pos_emb"][None, :T_total, :]

    rope_freqs = (
        precompute_rope_freqs(T_total, llm_cfg.d_model // llm_cfg.num_heads, llm_cfg.rope_theta)
        if llm_cfg.use_rope
        else None
    )

    block_fn = transformer_block
    if llm_cfg.use_remat:
        block_fn = jax.checkpoint(block_fn, static_argnums=(2,))

    def scan_fn(carry_x, blk_params):
        return block_fn(carry_x, blk_params, llm_cfg, rope_freqs), None

    x, _ = jax.lax.scan(scan_fn, x, llm_p["blocks"])
    x = apply_norm(x, llm_p["final_gamma"], llm_p.get("final_beta"), llm_cfg.use_rmsnorm)

    # Only project text positions to vocab logits (saves ~200 * 50304 * 4 bytes per sample!)
    x_text = x[:, V:, :]  # (B, T_txt, D_llm)
    logits = (x_text.astype(jnp.float32) @ params["llm"]["tok_emb"].T) / llm_cfg.mup_width_mult
    return logits


def vlm_loss_fn(
    params: dict,
    images: jnp.ndarray,
    input_ids: jnp.ndarray,
    target_ids: jnp.ndarray,
    loss_mask: jnp.ndarray,
    vlm_cfg: VLMConfig,
    freeze_vision: bool = True,
) -> jnp.ndarray:
    """Masked next-token cross-entropy loss on target answer tokens only."""
    logits = vlm_forward(params, images, input_ids, vlm_cfg, freeze_vision=freeze_vision)
    per_tok = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids)
    mask = loss_mask.astype(jnp.float32)
    return jnp.sum(per_tok * mask) / jnp.maximum(jnp.sum(mask), 1.0)


def build_vlm_optimizer(
    stage: str,
    learning_rate: float,
    max_steps: int,
    warmup_steps: int,
    weight_decay: float = 0.05,
    grad_clip: float = 1.0,
    unfreeze_vision: bool = False,
    vision_lr_mult: float = 0.1,
    llm_lr_mult: float = 0.25,
    update_schedule: bool = False,
):
    """
    Build stage-aware AdamW optimizer using `optax.multi_transform`:
      - stage='align': train projector only (vision & llm get `set_to_zero()` -> 0 optimizer state!)
      - stage='sft'  : train projector (1.0x LR) + llm (llm_lr_mult * LR) + optional vision (vision_lr_mult * LR)
    """
    # Optax includes warmup in decay_steps. Preserve the historical schedule for old runs.
    decay_steps = max_steps if update_schedule else max(1, max_steps - warmup_steps)
    base_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        end_value=learning_rate * 0.1,
    )

    def schedule(count):
        # AdamW uses zero-based counts. The fixed-step sweep trains on updates 1..N.
        return base_schedule(count + 1 if update_schedule else count)

    def make_adamw(lr_mult: float):
        return optax.chain(
            optax.clip_by_global_norm(grad_clip),
            optax.adamw(
                learning_rate=lambda s: schedule(s) * lr_mult,
                b1=0.9,
                b2=0.95,
                weight_decay=weight_decay,
            ),
        )

    transforms = {
        "frozen": optax.set_to_zero(),
        "projector": make_adamw(1.0),
        "llm": make_adamw(llm_lr_mult),
        "vision": make_adamw(vision_lr_mult),
    }

    def label_fn(params):
        labels = {}
        for top_key, subtree in params.items():
            if top_key == "projector":
                tag = "projector"
            elif top_key == "llm":
                tag = "llm" if stage == "sft" else "frozen"
            elif top_key == "vision":
                tag = "vision" if (stage == "sft" and unfreeze_vision) else "frozen"
            else:
                tag = "frozen"
            labels[top_key] = jax.tree_util.tree_map(lambda _: tag, subtree)
        return labels

    return optax.multi_transform(transforms, label_fn), schedule
