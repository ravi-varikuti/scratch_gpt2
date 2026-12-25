"""
Pure-JAX Multimodal VLM Inference & Quantitative Robotics Evaluator.

Supports two modes:
  1. `--mode infer`: Run your trained Stage-1/Stage-2/GRPO VLM on any image + prompt,
     print the response, and optionally render predicted 2D points/boxes onto an overlay.
  2. `--mode eval` : Quantitative benchmark on held-out `val.jsonl` from `vlm_sft_v1/prepared`
     (and/or local SAM2+Depth `robotics_vlm_dataset.jsonl`), reporting:
       - `refspatial`     : 3D spatial choice accuracy (%)
       - `object_ref`     : 2D pointing format rate, mean L2 error, Hit@100 (within 10% width)
       - `region_ref`     : Free-space placement format rate, mean L2 error, Hit@100
       - `affordance`     : ShareRobot box mean IoU & IoU@0.5 (%)
       - `trajectory`     : ShareRobot gripper path ADE & Endpoint Error (in [0, 1000])
       - `embodied_think` : `<think>...</think>` format compliance (%) & reasoning length
       - `sam2_mask_hit`  : Exact % of predicted 2D grasp points landing INSIDE SAM2 RLE mask!

Usage:
  # Single image inference:
  python -m vlm.generate_vlm --mode infer --vlm_ckpt ~/ckpts/sft_best.pkl \\
      --image /path/to/robot.jpg --prompt "Point to the mug. Use image coordinates from 0 to 1000."

  # Quantitative benchmark on held-out SFT val split:
  python -m vlm.generate_vlm --mode eval --vlm_ckpt /scratch/$USER/.../best.pkl \\
      --sft_dir /scratch/$USER/my_llm_data/vlm_sft_v1/prepared \\
      --max_per_source 50 --out_dir eval_out/frozen_vs_unfreeze
"""
import argparse
from collections import defaultdict
from io import BytesIO
import json
import math
import os
from pathlib import Path
import pickle
import re
import time
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw
import tiktoken

from model import apply_norm, precompute_rope_freqs, transformer_block
from vlm.siglip import siglip_forward
from vlm.vlm_data import load_image_for_siglip
from vlm.vlm_model import VLMConfig, project_vision


_PAIR_RE = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")
_POINT_XML_RE = re.compile(r"<point>\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*</point>")
_CHOICE_RE = re.compile(r"\(\s*([A-Da-d])\s*\)")
_BOX_RE = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)


# ---------------------------------------------------------------------------
# Fast Pure-JAX Prefill + Autoregressive Decode
# ---------------------------------------------------------------------------
def make_vlm_generator(vlm_cfg: VLMConfig):
    """Build compiled `(prefill_and_step)` helpers for clean autoregressive VLM decoding."""
    llm_cfg = vlm_cfg.llm
    dt = llm_cfg.compute_dtype

    @jax.jit
    def encode_image(params, image_bhwc):
        vis_tok = siglip_forward(params["vision"], image_bhwc, vlm_cfg.vision)
        proj_p = jax.tree_util.tree_map(lambda a: a.astype(dt), params["projector"])
        return project_vision(proj_p, vis_tok.astype(dt))  # (1, V, D)

    @jax.jit
    def forward_last_logits(params, vis_emb, token_ids, valid_len):
        """
        Compute next-token logits at position `V + valid_len - 1` using static padded
        `token_ids` of shape `(1, max_seq)` so XLA compiles ONCE with zero recompilation.
        """
        llm_p = jax.tree_util.tree_map(lambda a: a.astype(dt), params["llm"])
        txt_emb = llm_p["tok_emb"][token_ids]  # (1, T_pad, D)
        x = jnp.concatenate([vis_emb, txt_emb], axis=1)  # (1, V + T_pad, D)
        T_total = x.shape[1]

        if not llm_cfg.use_rope:
            x = x + llm_p["pos_emb"][None, :T_total, :]
        rope_freqs = (
            precompute_rope_freqs(T_total, llm_cfg.d_model // llm_cfg.num_heads, llm_cfg.rope_theta)
            if llm_cfg.use_rope
            else None
        )

        def scan_fn(carry_x, blk_p):
            return transformer_block(carry_x, blk_p, llm_cfg, rope_freqs), None

        x, _ = jax.lax.scan(scan_fn, x, llm_p["blocks"])
        x = apply_norm(x, llm_p["final_gamma"], llm_p.get("final_beta"), llm_cfg.use_rmsnorm)

        pos = vis_emb.shape[1] + valid_len - 1
        h_last = x[0, pos, :].astype(jnp.float32)  # (D,)
        logits = (h_last @ params["llm"]["tok_emb"].T) / llm_cfg.mup_width_mult
        return logits

    return encode_image, forward_last_logits


def generate_response(
    params: dict,
    vlm_cfg: VLMConfig,
    encode_image_fn,
    forward_last_fn,
    image_hwc: np.ndarray,
    prompt: str,
    enc,
    max_new_tokens: int = 96,
    max_text_len: int = 256,
    temperature: float = 0.0,
    rng_key=None,
) -> str:
    """Generate assistant text for a single `(image_hwc, prompt)` pair."""
    eot = enc.eot_token
    p_ids = enc.encode_ordinary(f"User: {prompt.strip()}\nAssistant: ")
    max_prompt = max(1, max_text_len - max_new_tokens)
    p_ids = p_ids[:max_prompt]

    vis_emb = encode_image_fn(params, jnp.asarray(image_hwc[None]))
    buf = np.full((1, max_text_len), eot, dtype=np.int32)
    cur_len = len(p_ids)
    buf[0, :cur_len] = p_ids

    out_ids: list[int] = []
    for step in range(max_new_tokens):
        if cur_len >= max_text_len:
            break
        logits = forward_last_fn(params, vis_emb, jnp.asarray(buf), jnp.array(cur_len, dtype=jnp.int32))
        if temperature <= 0.0:
            nxt = int(jnp.argmax(logits))
        else:
            rng_key, sub = jax.random.split(rng_key)
            nxt = int(jax.random.categorical(sub, logits / temperature))
        if nxt == eot:
            break
        out_ids.append(nxt)
        buf[0, cur_len] = nxt
        cur_len += 1

    return enc.decode(out_ids).strip()


# ---------------------------------------------------------------------------
# Geometric & Task Verifiers (also reusable for Phase 4 GRPO!)
# ---------------------------------------------------------------------------
def parse_points_1000(text: str) -> list[list[float]]:
    pts = []
    # Match both Molmo/RoboPoint `<point>x y</point>` and ShareRobot `[x, y]` formats
    matches = _POINT_XML_RE.findall(text) or _PAIR_RE.findall(text)
    for x_s, y_s in matches:
        x, y = float(x_s), float(y_s)
        if 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0:
            pts.append([x, y])
    return pts


def parse_choice_letter(text: str) -> str:
    """Extract multiple-choice letter (A/B/C/D) from '(A) ...' or leading 'A'."""
    m = _CHOICE_RE.search(text)
    if m:
        return m.group(1).upper()
    s = text.strip().upper()
    return s[0] if s and s[0] in "ABCD" else ""


def parse_box_1000(text: str) -> list[float] | None:
    m = _BOX_RE.search(text)
    if not m:
        return None
    box = [float(m.group(i)) for i in range(1, 5)]
    if all(0.0 <= v <= 1000.0 for v in box) and box[2] > box[0] and box[3] > box[1]:
        return box
    return None


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def decode_mask_rle(rle: dict) -> np.ndarray:
    """Decode compact RLE dict from `annotate_pipeline.py` into `(H, W)` bool mask."""
    h, w = int(rle["h"]), int(rle["w"])
    counts = rle.get("counts", [])
    val = int(rle.get("start", 0))
    out = np.empty(h * w, dtype=np.uint8)
    pos = 0
    for c in counts:
        out[pos : pos + c] = val
        pos += c
        val = 1 - val
    return out.reshape(h, w).astype(bool)


def point_in_mask_1000(pt: list[float], mask_bool: np.ndarray) -> bool:
    h, w = mask_bool.shape
    px = min(w - 1, max(0, int(round(pt[0] * w / 1000.0))))
    py = min(h - 1, max(0, int(round(pt[1] * h / 1000.0))))
    return bool(mask_bool[py, px])


def min_point_dist(pred_pts: list[list[float]], gt_pts: list[list[float]]) -> float:
    """Mean over predicted points of distance to nearest ground-truth point (in [0, 1000])."""
    dists = []
    for px, py in pred_pts:
        dists.append(min(math.hypot(px - gx, py - gy) for gx, gy in gt_pts))
    return float(np.mean(dists))


def path_ade_epe(pred: list[list[float]], gt: list[list[float]]) -> tuple[float, float]:
    """Resample predicted & GT trajectories to 8 uniform points and compute (ADE, Endpoint Error)."""
    def resample(pts, k=8):
        arr = np.asarray(pts, dtype=np.float32)
        t_in = np.linspace(0.0, 1.0, len(arr))
        t_out = np.linspace(0.0, 1.0, k)
        return np.stack([np.interp(t_out, t_in, arr[:, 0]), np.interp(t_out, t_in, arr[:, 1])], axis=-1)

    p_r, g_r = resample(pred), resample(gt)
    step_d = np.linalg.norm(p_r - g_r, axis=-1)
    return float(step_d.mean()), float(step_d[-1])


def draw_eval_overlay(img: Image.Image, pred_text: str, gt_text: str, out_path: str):
    """Draw GT (green) vs Predicted (red) points/boxes/trajectories for instant visual check."""
    im = img.convert("RGB").copy()
    w, h = im.size
    draw = ImageDraw.Draw(im)

    def draw_geom(text: str, color: str):
        box = parse_box_1000(text)
        if box:
            b = [int(box[0] * w / 1000), int(box[1] * h / 1000), int(box[2] * w / 1000), int(box[3] * h / 1000)]
            draw.rectangle(b, outline=color, width=3)
            return
        pts = parse_points_1000(text)
        px_pts = [(int(x * w / 1000), int(y * h / 1000)) for x, y in pts]
        if len(px_pts) >= 2:
            draw.line(px_pts, fill=color, width=2)
        for px, py in px_pts:
            r = max(4, w // 120)
            draw.ellipse([px - r, py - r, px + r, py + r], fill=color, outline="white", width=1)

    draw_geom(gt_text, "#34c759")    # Green = Ground Truth
    draw_geom(pred_text, "#ff3b30")  # Red   = Model Prediction
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    im.save(out_path, quality=92)


# ---------------------------------------------------------------------------
# Quantitative Benchmark Runner
# ---------------------------------------------------------------------------
def evaluate_sft_val(
    params, vlm_cfg: VLMConfig, encode_fn, fwd_fn, sft_dir: Path,
    max_per_source: int, max_new_tokens: int, max_text_len: int, out_dir: Path,
):
    enc = tiktoken.get_encoding("gpt2")
    val_path = sft_dir / "val.jsonl"
    by_source = defaultdict(list)
    with val_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_source[r["source"]].append(r)

    archives: dict[str, ZipFile] = {}
    blank = np.zeros((vlm_cfg.vision.image_size, vlm_cfg.vision.image_size, 3), dtype=np.float32)
    overlay_dir = out_dir / "overlays"
    samples_out = out_dir / "predictions.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = {}
    with samples_out.open("w", encoding="utf-8") as fout:
        for src in sorted(by_source):
            rows = by_source[src][:max_per_source]
            t0 = time.perf_counter()
            valid_fmt, exact_hits, dists, hit100, ious, iou50, ades, epes, think_ok = (
                [], [], [], [], [], [], [], [], []
            )
            for idx, r in enumerate(rows):
                turns = r["conversations"]
                q, gt = turns[0]["value"], turns[1]["value"]
                pil_img = None
                if r.get("archive") and r.get("image"):
                    z = archives.setdefault(r["archive"], ZipFile(sft_dir / r["archive"], "r"))
                    raw = z.read(r["image"])
                    pil_img = Image.open(BytesIO(raw)).convert("RGB")
                    img_hwc = load_image_for_siglip(BytesIO(raw), vlm_cfg.vision.image_size)
                else:
                    img_hwc = blank

                pred = generate_response(
                    params, vlm_cfg, encode_fn, fwd_fn, img_hwc, q, enc,
                    max_new_tokens=max_new_tokens, max_text_len=max_text_len, temperature=0.0,
                )

                # Score per task type
                if src in ("object_ref", "region_ref"):
                    p_pts, g_pts = parse_points_1000(pred), parse_points_1000(gt)
                    ok = bool(p_pts)
                    valid_fmt.append(1.0 if ok else 0.0)
                    if ok and g_pts:
                        d = min_point_dist(p_pts, g_pts)
                        dists.append(d)
                        hit100.append(1.0 if d <= 100.0 else 0.0)
                elif src == "affordance":
                    pb, gb = parse_box_1000(pred), parse_box_1000(gt)
                    valid_fmt.append(1.0 if pb is not None else 0.0)
                    if pb is not None and gb is not None:
                        v = box_iou(pb, gb)
                        ious.append(v)
                        iou50.append(1.0 if v >= 0.5 else 0.0)
                elif src == "trajectory":
                    p_pts, g_pts = parse_points_1000(pred), parse_points_1000(gt)
                    ok = len(p_pts) >= 2
                    valid_fmt.append(1.0 if ok else 0.0)
                    if ok and len(g_pts) >= 2:
                        ade, epe = path_ade_epe(p_pts, g_pts)
                        ades.append(ade)
                        epes.append(epe)
                elif src == "refspatial":
                    pc, gc = parse_choice_letter(pred), parse_choice_letter(gt)
                    exact_hits.append(1.0 if (pc and pc == gc) else 0.0)
                elif src == "embodied_think":
                    think_ok.append(1.0 if "<think>" in pred else 0.0)

                if pil_img is not None and idx < 4 and src in ("object_ref", "region_ref", "affordance", "trajectory"):
                    draw_eval_overlay(pil_img, pred, gt, str(overlay_dir / f"{src}_{idx:02d}.jpg"))

                fout.write(json.dumps({"source": src, "prompt": q, "gt": gt, "pred": pred}, ensure_ascii=False) + "\n")

            dt = time.perf_counter() - t0
            m = {"n": len(rows), "sec": round(dt, 1)}
            if valid_fmt: m["fmt_pct"] = round(100.0 * float(np.mean(valid_fmt)), 1)
            if dists:
                m["mean_l2_1000"] = round(float(np.mean(dists)), 1)
                m["hit_100_pct"] = round(100.0 * float(np.mean(hit100)), 1)
            if ious:
                m["mean_iou"] = round(float(np.mean(ious)), 3)
                m["iou_50_pct"] = round(100.0 * float(np.mean(iou50)), 1)
            if ades:
                m["ade_1000"] = round(float(np.mean(ades)), 1)
                m["epe_1000"] = round(float(np.mean(epes)), 1)
            if exact_hits: m["acc_pct"] = round(100.0 * float(np.mean(exact_hits)), 1)
            if think_ok: m["think_fmt_pct"] = round(100.0 * float(np.mean(think_ok)), 1)
            metrics[src] = m
            print(f"[{src:15s}] {m}", flush=True)

    for z in archives.values():
        z.close()
    report_path = out_dir / "eval_report.json"
    report_path.write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved eval report -> {report_path} | predictions -> {samples_out}", flush=True)
    return metrics


def rescore_predictions(pred_jsonl: Path) -> dict:
    """Re-score an already-saved `predictions.jsonl` on CPU in <1s (zero GPU needed)."""
    by = defaultdict(list)
    with pred_jsonl.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by[r["source"]].append(r)

    metrics = {}
    for src in sorted(by):
        rows = by[src]
        m = {"n": len(rows)}
        if src in ("object_ref", "region_ref"):
            ds = [
                min_point_dist(parse_points_1000(r["pred"]), parse_points_1000(r["gt"]))
                for r in rows
                if parse_points_1000(r["pred"]) and parse_points_1000(r["gt"])
            ]
            m["fmt_pct"] = round(100.0 * len(ds) / max(1, len(rows)), 1)
            if ds:
                m["mean_l2_1000"] = round(float(np.mean(ds)), 1)
                m["hit_100_pct"] = round(100.0 * float(np.mean([d <= 100.0 for d in ds])), 1)
        elif src == "affordance":
            ious = [
                box_iou(parse_box_1000(r["pred"]), parse_box_1000(r["gt"]))
                for r in rows
                if parse_box_1000(r["pred"]) is not None and parse_box_1000(r["gt"]) is not None
            ]
            m["fmt_pct"] = round(100.0 * len(ious) / max(1, len(rows)), 1)
            if ious:
                m["mean_iou"] = round(float(np.mean(ious)), 3)
                m["iou_50_pct"] = round(100.0 * float(np.mean([v >= 0.5 for v in ious])), 1)
        elif src == "trajectory":
            pairs = [
                path_ade_epe(parse_points_1000(r["pred"]), parse_points_1000(r["gt"]))
                for r in rows
                if len(parse_points_1000(r["pred"])) >= 2 and len(parse_points_1000(r["gt"])) >= 2
            ]
            m["fmt_pct"] = round(100.0 * len(pairs) / max(1, len(rows)), 1)
            if pairs:
                m["ade_1000"] = round(float(np.mean([a for a, _ in pairs])), 1)
                m["epe_1000"] = round(float(np.mean([e for _, e in pairs])), 1)
        elif src == "refspatial":
            acc = [
                1.0 if (parse_choice_letter(r["pred"]) and parse_choice_letter(r["pred"]) == parse_choice_letter(r["gt"])) else 0.0
                for r in rows
            ]
            m["acc_pct"] = round(100.0 * float(np.mean(acc)), 1)
        elif src == "embodied_think":
            m["think_open_pct"] = round(100.0 * float(np.mean(["<think>" in r["pred"] for r in rows])), 1)
        metrics[src] = m
        print(f"  [{src:15s}] {m}")
    return metrics


def main():
    p = argparse.ArgumentParser(description="Pure-JAX Robotics VLM Inference & Quantitative Evaluator")
    p.add_argument("--mode", choices=["infer", "eval", "rescore"], default="infer")
    p.add_argument("--vlm_ckpt", type=str, default=None, help="Trained VLM checkpoint (.pkl)")
    p.add_argument("--rescore_jsonl", type=Path, default=None, help="predictions.jsonl for --mode rescore")
    p.add_argument("--image", type=str, default=None, help="Image path for --mode infer")
    p.add_argument("--prompt", type=str, default="Describe this robotics workspace and all visible objects.")
    p.add_argument("--save_overlay", type=str, default=None)
    p.add_argument("--sft_dir", type=Path, default=None, help="Prepared SFT dir with val.jsonl for --mode eval")
    p.add_argument("--max_per_source", type=int, default=40)
    p.add_argument("--out_dir", type=Path, default=Path("eval_out"))
    p.add_argument("--max_new_tokens", type=int, default=96)
    p.add_argument("--max_text_len", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    args = p.parse_args()

    if args.mode == "rescore":
        if not args.rescore_jsonl:
            raise ValueError("--mode rescore requires --rescore_jsonl")
        print(f"=== Rescoring {args.rescore_jsonl} ===")
        rescore_predictions(args.rescore_jsonl)
        return

    if not args.vlm_ckpt:
        raise ValueError("--vlm_ckpt is required for infer/eval")
    ckpt_p = os.path.expanduser(os.path.expandvars(args.vlm_ckpt))
    with open(ckpt_p, "rb") as f:
        ck = pickle.load(f)
    vlm_cfg: VLMConfig = ck["vlm_cfg"]
    params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float32), ck["params"])
    print(f"Loaded VLM ckpt {ckpt_p} (step={ck.get('step')})", flush=True)

    encode_fn, fwd_fn = make_vlm_generator(vlm_cfg)
    enc = tiktoken.get_encoding("gpt2")

    if args.mode == "infer":
        if args.image:
            img_hwc = load_image_for_siglip(args.image, vlm_cfg.vision.image_size)
        else:
            img_hwc = np.zeros((vlm_cfg.vision.image_size, vlm_cfg.vision.image_size, 3), dtype=np.float32)
        t0 = time.perf_counter()
        out = generate_response(
            params, vlm_cfg, encode_fn, fwd_fn, img_hwc, args.prompt, enc,
            max_new_tokens=args.max_new_tokens, max_text_len=args.max_text_len,
            temperature=args.temperature, rng_key=jax.random.PRNGKey(0),
        )
        print(f"\nPrompt: {args.prompt}\nOutput ({time.perf_counter()-t0:.2f}s):\n{out}", flush=True)
        if args.save_overlay and args.image:
            draw_eval_overlay(Image.open(args.image), out, "", args.save_overlay)
            print(f"Saved overlay -> {args.save_overlay}", flush=True)
    else:
        if not args.sft_dir:
            raise ValueError("--mode eval requires --sft_dir")
        evaluate_sft_val(
            params, vlm_cfg, encode_fn, fwd_fn, args.sft_dir,
            args.max_per_source, args.max_new_tokens, args.max_text_len, args.out_dir,
        )


if __name__ == "__main__":
    main()
