"""
Phase 4: Pure-JAX Robotics-Native Verifiable RL (GRPO) for our 322M VLM.

Why this is clean and fast at 322M (~413M total VLM = ~0.8 GB BF16):
  - Everything runs synchronously in ONE JAX process on 1x H100/A100 80GB:
    zero weight-sync latency, zero off-policy staleness, < 15 GB total VRAM!
  - Uses a fused `jax.lax.scan` static KV-cache decoder with prefix-KV sharing
    across all G=8 rollouts per image (zero per-token CPU-GPU sync!).
  - Uses continuous, deterministic geometric rewards directly from our robotics tasks:
      * `object_ref` / `region_ref`: exp(-L2 / 100) + 0.2 * valid_format
      * `affordance`               : Box IoU + 0.2 * valid_box
      * `trajectory`               : exp(-ADE / 150) + 0.2 * valid_path
      * `refspatial`               : 1.0 exact 3D choice match / 0.0
      * `embodied_think`           : <think>...</think> structure & depth reward
  - DeepSeek-R1 GRPO objective with clipped ratio + Schulman unbiased KL penalty
    against the frozen Stage-2 SFT reference weights.

Usage:
  python -m vlm.grpo \\
      --vlm_ckpt /scratch/$USER/my_llm_ckpts/vlm_sft_XXXX/best.pkl \\
      --sft_dir /scratch/$USER/my_llm_data/vlm_sft_v1/prepared \\
      --ckpt_dir /scratch/$USER/my_llm_ckpts/vlm_grpo_320m \\
      --batch_size 8 --group_size 8 --max_steps 1000
"""
import argparse
from collections import defaultdict
from io import BytesIO
import json
import math
import os
from pathlib import Path
import pickle
import time
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tiktoken

from config import GPTConfig
from model import apply_norm, apply_rope, gelu_mlp, precompute_rope_freqs, rms_norm, swiglu_mlp
from vlm.generate_vlm import (
    box_iou,
    min_point_dist,
    parse_box_1000,
    parse_choice_letter,
    parse_points_1000,
    path_ade_epe,
)
from vlm.siglip import siglip_forward
from vlm.train_vlm import save_vlm_ckpt
from vlm.vlm_data import load_image_for_siglip
from vlm.vlm_model import VLMConfig, build_vlm_optimizer, project_vision, vlm_forward


RL_SOURCES = ("object_ref", "region_ref", "affordance", "trajectory", "refspatial")


# ---------------------------------------------------------------------------
# 1. Deterministic Geometric & Spatial Verifier (CPU, microseconds)
# ---------------------------------------------------------------------------
def score_rollout(source: str, pred: str, gt: str) -> float:
    """Compute dense verifiable reward in [0.0, 1.2] for one generated completion."""
    if source in ("object_ref", "region_ref"):
        p_pts, g_pts = parse_points_1000(pred), parse_points_1000(gt)
        if not p_pts or not g_pts:
            return 0.0
        d = min_point_dist(p_pts, g_pts)
        return 0.2 + math.exp(-d / 100.0)
    if source == "affordance":
        pb, gb = parse_box_1000(pred), parse_box_1000(gt)
        if pb is None or gb is None:
            return 0.0
        return 0.2 + box_iou(pb, gb)
    if source == "trajectory":
        p_pts, g_pts = parse_points_1000(pred), parse_points_1000(gt)
        if len(p_pts) < 2 or len(g_pts) < 2:
            return 0.0
        ade, _ = path_ade_epe(p_pts, g_pts)
        return 0.2 + math.exp(-ade / 150.0)
    if source == "refspatial":
        pc, gc = parse_choice_letter(pred), parse_choice_letter(gt)
        return 1.0 if (pc and pc == gc) else 0.0
    if source == "embodied_think":
        if pred.count("<think>") == 1 and pred.count("</think>") == 1:
            a, b = pred.index("<think>") + 7, pred.index("</think>")
            if b > a + 40 and len(pred[b + 8 :].strip()) >= 20:
                return 1.0
            return 0.4
        return 0.0
    return 0.0


# ---------------------------------------------------------------------------
# 2. Fused Static KV-Cache Rollout Engine (Prefill ONCE, Decode B*G in lax.scan)
# ---------------------------------------------------------------------------
def _cached_block_step(x, p, k_cache, v_cache, pos, valid_mask, cfg: GPTConfig, rope_cos, rope_sin):
    """Single-token or prefill transformer block update with static KV-cache."""
    B, T_in, D = x.shape
    H = cfg.num_heads
    H_kv = cfg.kv_heads
    Dh = D // H

    x1 = apply_norm(x, p["gamma1"], p.get("beta1"), cfg.use_rmsnorm)
    Q = (x1 @ p["Wq"]).reshape(B, T_in, H, Dh).transpose(0, 2, 1, 3)
    K = (x1 @ p["Wk"]).reshape(B, T_in, H_kv, Dh).transpose(0, 2, 1, 3)
    V = (x1 @ p["Wv"]).reshape(B, T_in, H_kv, Dh).transpose(0, 2, 1, 3)

    if cfg.use_qk_norm:
        Q = rms_norm(Q, p["q_gamma"])
        K = rms_norm(K, p["k_gamma"])
    if cfg.use_rope:
        Q = apply_rope(Q, rope_cos, rope_sin)
        K = apply_rope(K, rope_cos, rope_sin)

    # Write K, V into static cache at [:, :, pos : pos + T_in, :]
    k_cache = jax.lax.dynamic_update_slice(k_cache, K, (0, 0, pos, 0))
    v_cache = jax.lax.dynamic_update_slice(v_cache, V, (0, 0, pos, 0))

    K_full = k_cache
    V_full = v_cache
    if H_kv != H:
        rep = H // H_kv
        K_full = jnp.repeat(K_full, rep, axis=1)
        V_full = jnp.repeat(V_full, rep, axis=1)

    scale = (8.0 / Dh) if cfg.use_mup else (1.0 / math.sqrt(Dh))
    scores = jnp.einsum("bhtd,bhsd->bhts", Q.astype(jnp.float32), K_full.astype(jnp.float32)) * scale
    scores = jnp.where(valid_mask, scores, -1e9)
    weights = jax.nn.softmax(scores, axis=-1).astype(x.dtype)
    ctx = jnp.einsum("bhts,bhsd->bhtd", weights, V_full).transpose(0, 2, 1, 3).reshape(B, T_in, D)

    x = x + (ctx @ p["Wo"])
    x2 = apply_norm(x, p["gamma2"], p.get("beta2"), cfg.use_rmsnorm)
    x = x + (swiglu_mlp(x2, p) if cfg.use_swiglu else gelu_mlp(x2, p))
    return x, k_cache, v_cache


def make_rollout_fn(vlm_cfg: VLMConfig, max_prompt_len: int, max_new_tokens: int, group_size: int, eot: int):
    """Build compiled fused rollout sampler: `(params, imgs_B, prompt_ids_B, prompt_lens_B, temp, key)`."""
    llm_cfg = vlm_cfg.llm
    dt = llm_cfg.compute_dtype
    V = vlm_cfg.vision.num_patches
    prefix_len = V + max_prompt_len
    max_total = prefix_len + max_new_tokens
    Dh = llm_cfg.d_model // llm_cfg.num_heads
    H_kv = llm_cfg.kv_heads

    cos_full, sin_full = precompute_rope_freqs(max_total, Dh, llm_cfg.rope_theta)

    @jax.jit
    def sample_group_rollouts(params, imgs, prompt_ids, prompt_lens, temperature, rng_key):
        """
        Args:
            imgs:        (B, H, W, 3) float32
            prompt_ids:  (B, max_prompt_len) int32 (right-padded with eot)
            prompt_lens: (B,) int32 actual prompt token lengths (>= 1)
        Returns:
            comp_ids:    (B*G, max_new_tokens) int32
            comp_mask:   (B*G, max_new_tokens) float32 (1.0 up to & including first EOT)
        """
        B = imgs.shape[0]
        # 1. Encode B images ONCE + project to LLM space
        vis_tok = siglip_forward(params["vision"], imgs, vlm_cfg.vision)
        proj_p = jax.tree_util.tree_map(lambda a: a.astype(dt), params["projector"])
        vis_emb = project_vision(proj_p, vis_tok.astype(dt))  # (B, V, D)

        llm_p = jax.tree_util.tree_map(lambda a: a.astype(dt), params["llm"])
        txt_emb = llm_p["tok_emb"][prompt_ids]  # (B, max_prompt_len, D)
        x_pre = jnp.concatenate([vis_emb, txt_emb], axis=1)  # (B, prefix_len, D)
        if not llm_cfg.use_rope:
            x_pre = x_pre + llm_p["pos_emb"][None, :prefix_len, :]

        # Prefill B prompts ONCE into static KV-cache (n_layers, B, H_kv, max_total, Dh)
        k_init = jnp.zeros((llm_cfg.n_layers, B, H_kv, max_total, Dh), dtype=dt)
        v_init = jnp.zeros((llm_cfg.n_layers, B, H_kv, max_total, Dh), dtype=dt)
        q_idx = jnp.arange(prefix_len)[None, None, :, None]
        k_idx = jnp.arange(max_total)[None, None, None, :]
        # Causal mask over prefix positions [0..prefix_len)
        pre_mask = (k_idx <= q_idx) & (k_idx < prefix_len)
        cos_pre = cos_full[:, :, :prefix_len, :]
        sin_pre = sin_full[:, :, :prefix_len, :]

        def prefill_layer(carry_x, layer_in):
            blk_p, kc, vc = layer_in
            nx, nkc, nvc = _cached_block_step(carry_x, blk_p, kc, vc, 0, pre_mask, llm_cfg, cos_pre, sin_pre)
            return nx, (nkc, nvc)

        x_out, (k_cache, v_cache) = jax.lax.scan(prefill_layer, x_pre, (llm_p["blocks"], k_init, v_init))
        x_out = apply_norm(x_out, llm_p["final_gamma"], llm_p.get("final_beta"), llm_cfg.use_rmsnorm)

        # Grab logits at each sample's true last prompt token: V + prompt_lens - 1
        last_pos = V + prompt_lens - 1  # (B,)
        h_last = x_out[jnp.arange(B), last_pos, :].astype(jnp.float32)  # (B, D)
        first_logits = (h_last @ params["llm"]["tok_emb"].T) / llm_cfg.mup_width_mult  # (B, Vocab)

        # 2. Repeat KV-cache & first logits G times -> BG parallel rollouts!
        BG = B * group_size
        k_bg = jnp.repeat(k_cache, group_size, axis=1)  # (L, BG, H_kv, max_total, Dh)
        v_bg = jnp.repeat(v_cache, group_size, axis=1)
        first_logits_bg = jnp.repeat(first_logits, group_size, axis=0)  # (BG, Vocab)
        valid_prefix_end = jnp.repeat(V + prompt_lens, group_size, axis=0)  # (BG,)

        rng_key, k0 = jax.random.split(rng_key)
        tok0 = jax.random.categorical(k0, first_logits_bg / temperature).astype(jnp.int32)  # (BG,)
        done0 = tok0 == eot

        # 3. Fused lax.scan autoregressive decode for remaining tokens
        def decode_step(carry, step_idx):
            cur_tok, kc, vc, done, rkey = carry
            pos = prefix_len + step_idx  # write generated tokens starting at prefix_len
            x_t = llm_p["tok_emb"][cur_tok][:, None, :]  # (BG, 1, D)
            if not llm_cfg.use_rope:
                x_t = x_t + llm_p["pos_emb"][pos][None, None, :]

            # Attend to real prefix [0..valid_prefix_end) AND generated tokens [prefix_len..pos]
            k_pos = jnp.arange(max_total)[None, None, None, :]
            attn_mask = (k_pos < valid_prefix_end[:, None, None, None]) | (
                (k_pos >= prefix_len) & (k_pos <= pos)
            )
            cos_t = cos_full[:, :, pos, :][:, :, None, :]
            sin_t = sin_full[:, :, pos, :][:, :, None, :]

            def step_layer(cx, layer_in):
                blk_p, lkc, lvc = layer_in
                nx, nkc, nvc = _cached_block_step(cx, blk_p, lkc, lvc, pos, attn_mask, llm_cfg, cos_t, sin_t)
                return nx, (nkc, nvc)

            x_t, (kc, vc) = jax.lax.scan(step_layer, x_t, (llm_p["blocks"], kc, vc))
            x_t = apply_norm(x_t, llm_p["final_gamma"], llm_p.get("final_beta"), llm_cfg.use_rmsnorm)
            logits = (x_t[:, 0, :].astype(jnp.float32) @ params["llm"]["tok_emb"].T) / llm_cfg.mup_width_mult

            rkey, sub = jax.random.split(rkey)
            nxt_tok = jax.random.categorical(sub, logits / temperature).astype(jnp.int32)
            nxt_tok = jnp.where(done, jnp.int32(eot), nxt_tok)
            nxt_done = done | (nxt_tok == eot)
            return (nxt_tok, kc, vc, nxt_done, rkey), (cur_tok, (~done).astype(jnp.float32))

        # Note: token 0 is emitted on step 0, so run max_new_tokens steps
        init_carry = (tok0, k_bg, v_bg, jnp.zeros((BG,), dtype=bool), rng_key)
        _, (comp_ids_t, comp_mask_t) = jax.lax.scan(decode_step, init_carry, jnp.arange(max_new_tokens))
        # Transpose from (max_new_tokens, BG) -> (BG, max_new_tokens)
        return comp_ids_t.T, comp_mask_t.T

    return sample_group_rollouts


# ---------------------------------------------------------------------------
# 3. Sequence Log-Prob & Clipped GRPO + KL Loss
# ---------------------------------------------------------------------------
def sequence_log_probs(params, imgs, input_ids, target_ids, vlm_cfg: VLMConfig, freeze_vision: bool = True):
    """Per-token log-probabilities `(BG, T)` for target_ids under `params`."""
    logits = vlm_forward(params, imgs, input_ids, vlm_cfg, freeze_vision=freeze_vision)
    log_p = jax.nn.log_softmax(logits, axis=-1)
    return jnp.take_along_axis(log_p, target_ids[:, :, None], axis=-1)[:, :, 0]


def make_grpo_update_fn(tx, vlm_cfg: VLMConfig, clip_eps: float, beta_kl: float, freeze_vision: bool):
    @jax.jit
    def compute_ref_and_old_lp(params, ref_params, imgs_bg, in_ids, tgt_ids):
        old_lp = jax.lax.stop_gradient(sequence_log_probs(params, imgs_bg, in_ids, tgt_ids, vlm_cfg, True))
        ref_lp = jax.lax.stop_gradient(sequence_log_probs(ref_params, imgs_bg, in_ids, tgt_ids, vlm_cfg, True))
        return old_lp, ref_lp

    @jax.jit
    def grpo_step(params, opt_state, imgs_bg, in_ids, tgt_ids, comp_mask, old_lp, ref_lp, advantages):
        def loss_fn(p):
            new_lp = sequence_log_probs(p, imgs_bg, in_ids, tgt_ids, vlm_cfg, freeze_vision=freeze_vision)
            # Clipped GRPO policy ratio
            log_ratio = jnp.clip(new_lp - old_lp, -10.0, 10.0)
            ratio = jnp.exp(log_ratio)
            adv = advantages[:, None]
            surr1 = ratio * adv
            surr2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            pg_loss = -jnp.minimum(surr1, surr2)

            # Schulman unbiased KL(pi_theta || pi_ref) >= 0 (DeepSeek-R1)
            log_ref_diff = jnp.clip(ref_lp - new_lp, -10.0, 10.0)
            kl = jnp.exp(log_ref_diff) - log_ref_diff - 1.0

            tok_loss = pg_loss + beta_kl * kl
            denom = jnp.maximum(jnp.sum(comp_mask), 1.0)
            mean_loss = jnp.sum(tok_loss * comp_mask) / denom
            mean_kl = jnp.sum(kl * comp_mask) / denom
            return mean_loss, mean_kl

        (loss, mean_kl), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        grad_norm = optax.global_norm(grads)
        # Skip update safely if grad_norm or loss is non-finite (prevents NaN corruption)
        is_finite = jnp.isfinite(loss) & jnp.isfinite(grad_norm)
        updates, cand_opt_state = tx.update(grads, opt_state, params)
        cand_params = optax.apply_updates(params, updates)
        new_params = jax.tree_util.tree_map(lambda n, o: jnp.where(is_finite, n, o), cand_params, params)
        new_opt_state = jax.tree_util.tree_map(lambda n, o: jnp.where(is_finite, n, o), cand_opt_state, opt_state)
        return new_params, new_opt_state, loss, mean_kl, grad_norm

    return compute_ref_and_old_lp, grpo_step


# ---------------------------------------------------------------------------
# 4. RL Prompt Sampler from Prepared SFT Directory
# ---------------------------------------------------------------------------
class GRPOPromptLoader:
    def __init__(self, sft_dir: Path, sources: tuple[str, ...], image_size: int, max_prompt_len: int, seed: int = 0):
        self.sft_dir = Path(sft_dir)
        self.image_size = image_size
        self.max_prompt_len = max_prompt_len
        self.enc = tiktoken.get_encoding("gpt2")
        self.eot = self.enc.eot_token
        self.rng = np.random.default_rng(seed)
        self.archives: dict[str, ZipFile] = {}
        self.blank = np.zeros((image_size, image_size, 3), dtype=np.float32)

        allowed = set(sources)
        self.records = []
        self.by_source: dict[str, list[dict]] = defaultdict(list)
        with (self.sft_dir / "train.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("source") in allowed:
                    self.records.append(r)
                    self.by_source[r["source"]].append(r)
        if not self.records:
            raise ValueError(f"No GRPO records found for sources={sources} in {sft_dir}")
        self.active_sources = sorted(self.by_source.keys())

    def sample_prompts(self, batch_size: int):
        # Stratified round-robin sampling across active sources so every step has a balanced
        # task mix (eliminates noisy task-mix spikes in rl/mean_reward!).
        chosen = []
        for i in range(batch_size):
            src = self.active_sources[i % len(self.active_sources)]
            pool = self.by_source[src]
            chosen.append(pool[int(self.rng.integers(0, len(pool)))])

        imgs, p_ids_list, p_lens, meta = [], [], [], []
        for r in chosen:
            if r.get("archive") and r.get("image"):
                z = self.archives.setdefault(r["archive"], ZipFile(self.sft_dir / r["archive"], "r"))
                img = load_image_for_siglip(BytesIO(z.read(r["image"])), self.image_size)
            else:
                img = self.blank.copy()
            q = r["conversations"][0]["value"]
            gt = r["conversations"][1]["value"]
            ids = self.enc.encode_ordinary(f"User: {q.strip()}\nAssistant: ")[: self.max_prompt_len]
            arr = np.full((self.max_prompt_len,), self.eot, dtype=np.int32)
            arr[: len(ids)] = ids
            imgs.append(img)
            p_ids_list.append(arr)
            p_lens.append(max(1, len(ids)))
            meta.append((r["source"], gt, ids))
        return (
            np.stack(imgs, axis=0),
            np.stack(p_ids_list, axis=0),
            np.array(p_lens, dtype=np.int32),
            meta,
        )


def pack_rollouts_for_update(prompt_meta, comp_ids_bg: np.ndarray, comp_mask_bg: np.ndarray,
                             group_size: int, max_seq_len: int, eot: int):
    """Pack `(prompt + generated_completion)` into aligned `(in_ids, tgt_ids, comp_mask)` for policy update."""
    BG = comp_ids_bg.shape[0]
    in_ids = np.full((BG, max_seq_len), eot, dtype=np.int32)
    tgt_ids = np.full((BG, max_seq_len), eot, dtype=np.int32)
    upd_mask = np.zeros((BG, max_seq_len), dtype=np.float32)

    for b, (_, _, p_ids) in enumerate(prompt_meta):
        p_len = len(p_ids)
        for g in range(group_size):
            row = b * group_size + g
            c_len = int(comp_mask_bg[row].sum())
            c_toks = comp_ids_bg[row, :c_len].tolist()
            full = (p_ids + c_toks)[: max_seq_len + 1]
            valid = max(0, len(full) - 1)
            if valid > 0:
                in_ids[row, :valid] = full[:valid]
                tgt_ids[row, :valid] = full[1 : valid + 1]
                start = max(0, p_len - 1)
                if start < valid:
                    upd_mask[row, start:valid] = 1.0
    return in_ids, tgt_ids, upd_mask


def main():
    p = argparse.ArgumentParser(description="Pure-JAX Robotics-Native Verifiable RL (GRPO)")
    p.add_argument("--vlm_ckpt", type=str, required=True, help="Stage-2 SFT VLM checkpoint (.pkl)")
    p.add_argument("--sft_dir", type=Path, required=True, help="Prepared SFT dir with train.jsonl & ZIPs")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints/vlm_grpo")
    p.add_argument("--sources", nargs="+", default=list(RL_SOURCES))
    p.add_argument("--batch_size", type=int, default=4, help="Prompts per GRPO step (effective rollouts = B * G)")
    p.add_argument("--group_size", type=int, default=8, help="Rollouts per prompt (G)")
    p.add_argument("--max_prompt_len", type=int, default=96)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--beta_kl", type=float, default=0.02)
    p.add_argument("--learning_rate", type=float, default=5e-6)
    p.add_argument("--llm_lr_mult", type=float, default=0.5)
    p.add_argument("--unfreeze_vision", action="store_true")
    p.add_argument("--vision_lr_mult", type=float, default=0.1)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--warmup_steps", type=int, default=30)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--project", type=str, default="jax-robotics-vlm")
    p.add_argument("--wandb_group", type=str, default="vlm_grpo_320m")
    p.add_argument("--run_name", type=str, default="grpo_320m")
    args = p.parse_args()

    ckpt_p = os.path.expanduser(os.path.expandvars(args.vlm_ckpt))
    with open(ckpt_p, "rb") as f:
        ck = pickle.load(f)
    vlm_cfg: VLMConfig = ck["vlm_cfg"]
    params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float32), ck["params"])
    # Frozen SFT reference model in compute_dtype (~0.8 GB for 413M VLM!)
    ref_params = jax.tree_util.tree_map(lambda a: a.astype(vlm_cfg.llm.compute_dtype), params)
    print(f"Loaded SFT checkpoint for GRPO: {ckpt_p} (step={ck.get('step')})", flush=True)

    loader = GRPOPromptLoader(args.sft_dir, tuple(args.sources), vlm_cfg.vision.image_size, args.max_prompt_len, args.seed)
    enc = loader.enc
    print(f"GRPO prompt pool: {len(loader.records):,} examples across {args.sources}", flush=True)

    tx, schedule = build_vlm_optimizer(
        stage="sft",
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        grad_clip=1.0,
        unfreeze_vision=args.unfreeze_vision,
        vision_lr_mult=args.vision_lr_mult,
        llm_lr_mult=args.llm_lr_mult,
    )
    opt_state = tx.init(params)

    rollout_fn = make_rollout_fn(vlm_cfg, args.max_prompt_len, args.max_new_tokens, args.group_size, enc.eot_token)
    ref_lp_fn, grpo_step_fn = make_grpo_update_fn(tx, vlm_cfg, args.clip_eps, args.beta_kl, not args.unfreeze_vision)
    max_seq_len = args.max_prompt_len + args.max_new_tokens

    wandb_run = None
    if not args.no_wandb:
        import wandb
        wandb_run = wandb.init(project=args.project, group=args.wandb_group, name=args.run_name, config=vars(args))

    rng_key = jax.random.PRNGKey(args.seed)
    ckpt_path = os.path.join(args.ckpt_dir, "latest.pkl")
    t0 = time.perf_counter()
    reward_ema = None

    for step in range(args.max_steps):
        imgs_b, p_ids_b, p_lens_b, meta = loader.sample_prompts(args.batch_size)
        rng_key, r_sub = jax.random.split(rng_key)

        # 1. Parallel batched rollouts (B * G) inside fused lax.scan
        comp_ids_bg, comp_mask_bg = rollout_fn(
            params, jnp.asarray(imgs_b), jnp.asarray(p_ids_b), jnp.asarray(p_lens_b),
            jnp.float32(args.temperature), r_sub,
        )
        comp_ids_np = np.asarray(comp_ids_bg)
        comp_mask_np = np.asarray(comp_mask_bg)

        # 2. Deterministic CPU verification + Group-Relative Advantages
        rewards = np.zeros((args.batch_size, args.group_size), dtype=np.float32)
        src_rewards = defaultdict(list)
        for b, (src, gt, _) in enumerate(meta):
            for g in range(args.group_size):
                row = b * args.group_size + g
                c_len = int(comp_mask_np[row].sum())
                text = enc.decode(comp_ids_np[row, :c_len].tolist()).strip()
                r_val = score_rollout(src, text, gt)
                rewards[b, g] = r_val
                src_rewards[src].append(r_val)

        grp_mean = rewards.mean(axis=1, keepdims=True)
        grp_std = rewards.std(axis=1, keepdims=True)
        nonzero_frac = float((grp_std > 1e-6).mean())
        advantages = np.where(grp_std > 1e-6, (rewards - grp_mean) / (grp_std + 1e-6), 0.0).reshape(-1)

        # 3. Pack rollouts & run Clipped GRPO + KL update
        in_ids, tgt_ids, upd_mask = pack_rollouts_for_update(
            meta, comp_ids_np, comp_mask_np, args.group_size, max_seq_len, enc.eot_token
        )
        imgs_bg = jnp.asarray(np.repeat(imgs_b, args.group_size, axis=0))
        in_j, tgt_j, mask_j, adv_j = map(jnp.asarray, (in_ids, tgt_ids, upd_mask, advantages))

        old_lp, ref_lp = ref_lp_fn(params, ref_params, imgs_bg, in_j, tgt_j)
        params, opt_state, loss, mean_kl, gnorm = grpo_step_fn(
            params, opt_state, imgs_bg, in_j, tgt_j, mask_j, old_lp, ref_lp, adv_j
        )

        mean_r = float(rewards.mean())
        reward_ema = mean_r if reward_ema is None else (0.9 * reward_ema + 0.1 * mean_r)

        if step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.max_steps:
            dt = time.perf_counter() - t0
            t0 = time.perf_counter()
            mean_len = float(comp_mask_np.sum(axis=1).mean())
            print(
                f"step {step + 1:5d} | reward {mean_r:.3f} (ema={reward_ema:.3f}, nz={nonzero_frac:.0%}) | "
                f"kl {float(mean_kl):.4f} | loss {float(loss):.4f} | gnorm {float(gnorm):.3f} | "
                f"len {mean_len:.1f} | {dt:.1f}s",
                flush=True,
            )
            if wandb_run is not None:
                log_d = {
                    "rl/mean_reward": mean_r,
                    "rl/reward_ema": reward_ema,
                    "rl/nonzero_std_frac": nonzero_frac,
                    "rl/kl": float(mean_kl),
                    "rl/loss": float(loss),
                    "rl/grad_norm": float(gnorm),
                    "rl/mean_gen_len": mean_len,
                    "rl/lr": float(schedule(step)),
                }
                for s_k, vals in src_rewards.items():
                    log_d[f"rl/reward_{s_k}"] = float(np.mean(vals))
                wandb_run.log(log_d, step=step)

        if (step + 1) % args.save_every == 0 or step + 1 == args.max_steps:
            save_vlm_ckpt(ckpt_path, step + 1, params, opt_state, vlm_cfg)
            print(f"Saved GRPO checkpoint -> {ckpt_path}", flush=True)

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
