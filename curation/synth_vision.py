"""
Vision-Language Synthetic Robotics Annotator (OpenAI-compatible Vision API / local vLLM VLM).

Maximizes ROI per API token on robotics frames (BridgeData, DROID, LeRobot, or your own
robot camera images) by extracting FOUR training signals in a single structured pass:
  1. `dense_caption` : Scene & tabletop layout description (Stage 1 VLM alignment)
  2. `objects_2d`    : Normalized [x, y] object/gripper center points in [0, 1000] (2D pointing + GRPO)
  3. `spatial_qa`    : Spatial & physical reasoning Q&A with `<think>...</think>` traces (Stage 2 SFT)
  4. `next_subtask`  : Embodied manipulation subtask + grasp/collision reasoning (VLA bridge)

Cost-control features:
  - Resizes images to `--image_size` (default 384px, matching SigLIP) before JPEG encoding
  - Tracks prompt + completion tokens live and stops cleanly at `--max_total_tokens`
  - Resumable JSONL output (skips already-annotated image IDs on restart)
  - Supports any OpenAI-compatible Vision API (set API key via env var, never in code)
  - Also supports local open VLMs (e.g. nvidia/Cosmos-Reason1-7B served via vLLM)

Usage:
  # Dry-run local smoke test (no API key / network needed):
  python -m curation.synth_vision --image_dir /tmp/test_imgs --out_path /tmp/vis.jsonl --backend dry_run

  # Frontier Vision API (set OPENAI_API_KEY in shell; pass exact model ID):
  export OPENAI_API_KEY="sk-..."
  python -m curation.synth_vision \\
      --image_dir /scratch/$USER/robot_frames \\
      --out_path /scratch/$USER/my_llm_data/synth/vision_robotics.jsonl \\
      --model <your-vision-model-id> \\
      --max_total_tokens 5000000 \\
      --workers 8
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import io
import json
import os
import threading
import time


SYSTEM_PROMPT = (
    "You are an expert robotics vision-language annotator creating high-precision training data "
    "for an embodied manipulation VLM. Respond with valid JSON only (no markdown fences)."
)

USER_PROMPT = (
    "Analyze this robotics workspace image and return a single JSON object with exact keys:\n"
    '  "dense_caption": detailed 2-3 sentence description of the robot arm/gripper, tabletop surface, '
    "and all visible objects with their spatial relationships.\n"
    '  "objects_2d": list of up to 8 objects, each {"label": str, "point": [x, y]} where x, y are '
    "integers in [0, 1000] (0=left/top, 1000=right/bottom) marking the object's graspable center.\n"
    '  "spatial_qa": list of 2 objects, each {"question": str, "answer": "<think>...</think> ..."} '
    "testing 3D spatial relations (left/right/behind/occlusion/grasp feasibility/collision risk).\n"
    '  "next_subtask": concise embodied planning reasoning inside <think>...</think> followed by the '
    "most logical next manipulation skill and grasp strategy."
)


def encode_image_b64(path: str, image_size: int = 384, jpeg_quality: int = 85) -> str:
    """Resize image to max(H, W) <= image_size and return base64 JPEG data URL."""
    from PIL import Image

    with Image.open(path) as img:
        img = img.convert("RGB")
        if max(img.size) > image_size:
            img.thumbnail((image_size, image_size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def validate_annotation(data: dict) -> tuple[bool, str]:
    """Verify required keys, 2D point bounds, and <think> tags."""
    if not isinstance(data, dict):
        return False, "not_dict"
    for k in ("dense_caption", "objects_2d", "spatial_qa", "next_subtask"):
        if k not in data:
            return False, f"missing_{k}"
    if not isinstance(data["dense_caption"], str) or len(data["dense_caption"].strip()) < 30:
        return False, "bad_caption"
    if not isinstance(data["objects_2d"], list):
        return False, "bad_objects"
    for obj in data["objects_2d"]:
        pt = obj.get("point") if isinstance(obj, dict) else None
        if not (isinstance(pt, list) and len(pt) == 2 and all(isinstance(v, (int, float)) and 0 <= v <= 1000 for v in pt)):
            return False, "bad_point_bounds"
    if not isinstance(data["spatial_qa"], list) or len(data["spatial_qa"]) == 0:
        return False, "bad_spatial_qa"
    for qa in data["spatial_qa"]:
        ans = qa.get("answer", "") if isinstance(qa, dict) else ""
        if "<think>" not in ans or "</think>" not in ans:
            return False, "missing_think_in_qa"
    return True, "ok"


def parse_json_response(raw: str) -> dict | None:
    text = raw.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None
        return None


def annotate_dry_run(image_path: str) -> tuple[dict, int]:
    sample = {
        "dense_caption": (
            "A tabletop manipulation workspace with a parallel-jaw robot gripper positioned above "
            "a red ceramic mug on the left and a blue plastic bowl on the right."
        ),
        "objects_2d": [
            {"label": "red ceramic mug", "point": [320, 540]},
            {"label": "blue plastic bowl", "point": [690, 560]},
        ],
        "spatial_qa": [
            {
                "question": "Which object is to the left of the blue plastic bowl?",
                "answer": (
                    "<think>The blue bowl is at x=690 and the red mug is at x=320. "
                    "Since 320 < 690, the red ceramic mug is to the left.</think> "
                    "The red ceramic mug is to the left of the blue plastic bowl."
                ),
            }
        ],
        "next_subtask": (
            "<think>Top-down approach over the mug rim avoids colliding with the nearby bowl.</think> "
            "Move to pre-grasp above the red ceramic mug rim and close gripper gently."
        ),
    }
    return sample, 450


def annotate_api(client, model: str, image_path: str, image_size: int, max_tokens: int, detail: str) -> tuple[dict | None, int]:
    data_url = encode_image_b64(image_path, image_size=image_size)
    resp = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        temperature=0.3,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": USER_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url, "detail": detail}},
                ],
            },
        ],
    )
    raw = resp.choices[0].message.content or ""
    tokens = getattr(resp.usage, "total_tokens", 0) or 0
    return parse_json_response(raw), int(tokens)


def discover_images(image_dir: str) -> list[str]:
    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(image_dir, "**", ext), recursive=True))
    return sorted(set(paths))


def load_done_paths(out_path: str) -> set[str]:
    done = set()
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    done.add(json.loads(line)["image_path"])
                except Exception:
                    continue
    return done


def main():
    p = argparse.ArgumentParser(description="Vision-Language Synthetic Robotics Annotator")
    p.add_argument("--image_dir", type=str, required=True, help="Directory of robot/workspace images")
    p.add_argument("--out_path", type=str, required=True, help="Output JSONL path")
    p.add_argument("--backend", choices=["api", "dry_run"], default="api")
    p.add_argument("--model", type=str, default="gpt-4o-mini", help="Vision model ID on your API endpoint")
    p.add_argument("--api_base", type=str, default=None, help="Optional custom OpenAI-compatible base URL")
    p.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY")
    p.add_argument("--image_size", type=int, default=384, help="Resize longest edge before upload (saves tokens)")
    p.add_argument("--detail", choices=["low", "high", "auto"], default="low")
    p.add_argument("--max_tokens", type=int, default=700)
    p.add_argument("--max_samples", type=int, default=0, help="0 = all images")
    p.add_argument("--max_total_tokens", type=int, default=0, help="Hard token budget cap (0 = unlimited)")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
    all_imgs = discover_images(args.image_dir)
    if args.max_samples > 0:
        all_imgs = all_imgs[: args.max_samples]
    done = load_done_paths(args.out_path)
    pending = [p_img for p_img in all_imgs if p_img not in done]
    print(f"Found {len(all_imgs):,} images | Done: {len(done):,} | Pending: {len(pending):,}", flush=True)
    if not pending:
        return

    client = None
    if args.backend == "api":
        from openai import OpenAI

        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise EnvironmentError(f"Set environment variable {args.api_key_env} before running --backend api")
        client = OpenAI(api_key=api_key, base_url=args.api_base)

    lock = threading.Lock()
    stop_event = threading.Event()
    total_tokens = 0
    accepted = 0
    rejected = 0
    t0 = time.perf_counter()

    def process_one(img_path: str):
        if stop_event.is_set():
            return img_path, None, 0, "budget_reached"
        try:
            if args.backend == "dry_run":
                parsed, toks = annotate_dry_run(img_path)
            else:
                parsed, toks = annotate_api(client, args.model, img_path, args.image_size, args.max_tokens, args.detail)
            ok, reason = validate_annotation(parsed)
            return img_path, (parsed if ok else None), toks, reason
        except Exception as e:
            return img_path, None, 0, f"error:{type(e).__name__}"

    with open(args.out_path, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_one, img) for img in pending]
        for idx, fut in enumerate(as_completed(futs), 1):
            img_path, parsed, toks, reason = fut.result()
            with lock:
                total_tokens += toks
                if parsed is not None:
                    accepted += 1
                    record = {
                        "image_path": img_path,
                        "model": args.model,
                        **parsed,
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fout.flush()
                elif reason != "budget_reached":
                    rejected += 1

                if args.max_total_tokens > 0 and total_tokens >= args.max_total_tokens:
                    stop_event.set()

                if idx % 25 == 0 or idx == len(pending) or stop_event.is_set():
                    dt = time.perf_counter() - t0
                    print(
                        f"Progress {idx:,}/{len(pending):,} ({idx/max(dt,1e-6):.1f} img/s) | "
                        f"accepted={accepted} rejected={rejected} | tokens_used={total_tokens:,}",
                        flush=True,
                    )
                if stop_event.is_set():
                    print(f"Reached --max_total_tokens={args.max_total_tokens:,}; stopping cleanly.", flush=True)
                    break


if __name__ == "__main__":
    main()
