"""
Multi-Task Robotics VLM Dataset Loader (Stage 1 Alignment & Stage 2 Multimodal SFT).

Reads JSONL files produced by `annotate_pipeline.py` (or standard image-caption JSONL)
and expands each robotics image into clean `(prompt, target)` training pairs:
  - Stage 1 (`align`): `dense_caption` (image -> workspace & object description)
  - Stage 2 (`sft`)  :
      1. Dense workspace captioning
      2. 2D object grounding & SAM2-verified grasp pointing (`bbox_1000`, `point_1000`)
      3. Verified 3D depth / spatial reasoning QA (`<think>...</think>`)
      4. Embodied manipulation subtask planning (`next_subtask`)

Returns batches of:
  - `images`     : (B, H, W, 3) float32 normalized to [-1, 1] (exact SigLIP range)
  - `input_ids`  : (B, T_txt) int32
  - `target_ids` : (B, T_txt) int32 (shifted by 1 token)
  - `loss_mask`  : (B, T_txt) float32 (1.0 on target answer + EOT tokens, 0.0 on prompt & pad)
"""
import json
import os
import random
import numpy as np
from PIL import Image
import tiktoken


def load_image_for_siglip(path: str, image_size: int = 224) -> np.ndarray:
    """Load RGB image, resize to (image_size, image_size), normalize to [-1, 1] float32."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return (arr - 0.5) / 0.5


def expand_record_to_pairs(rec: dict, stage: str) -> list[tuple[str, str, str]]:
    """Expand one JSONL record into `(image_path, prompt, target)` tuples."""
    img_path = rec.get("image_path")
    if not img_path or not os.path.exists(img_path):
        return []

    pairs: list[tuple[str, str, str]] = []

    # 1. Dense caption (used in BOTH Stage 1 align and Stage 2 sft)
    cap = rec.get("dense_caption") or rec.get("caption")
    if isinstance(cap, str) and len(cap.strip()) >= 15:
        pairs.append((
            img_path,
            "User: Describe this robotics workspace and all visible objects.\nAssistant: ",
            cap.strip(),
        ))

    if stage == "align":
        return pairs

    # 2. SAM2-verified 2D object grounding + grasp pointing
    objects = rec.get("objects") or rec.get("objects_2d") or []
    if objects:
        # Full scene object list
        lines = []
        for o in objects[:8]:
            if isinstance(o, dict) and o.get("label") and o.get("point_1000"):
                b = o.get("bbox_1000")
                pt = o["point_1000"]
                d = o.get("rel_depth")
                d_str = f", depth={d:.2f}" if isinstance(d, (int, float)) else ""
                b_str = f"bbox={b}, " if b else ""
                lines.append(f"- {o['label']}: {b_str}grasp_point={pt}{d_str}")
        if lines:
            pairs.append((
                img_path,
                "User: Locate the visible objects and give their bounding boxes and 2D grasp points in [0, 1000].\nAssistant: ",
                "\n".join(lines),
            ))

        # Single-object 2D affordance pointing (great for GRPO alignment!)
        for o in objects[:3]:
            if isinstance(o, dict) and o.get("label") and o.get("point_1000"):
                pairs.append((
                    img_path,
                    f"User: Point to the best 2D grasp center of the {o['label']} in [0, 1000].\nAssistant: ",
                    f"{o['point_1000']}",
                ))

    # 3. Spatial & verified 3D depth QA
    for qa in rec.get("spatial_qa") or []:
        if isinstance(qa, dict) and qa.get("question") and qa.get("answer"):
            pairs.append((
                img_path,
                f"User: {str(qa['question']).strip()}\nAssistant: ",
                str(qa["answer"]).strip(),
            ))

    # 4. Embodied subtask planning
    subtask = rec.get("next_subtask")
    if isinstance(subtask, str) and len(subtask.strip()) >= 15:
        hint = str(rec.get("task_hint") or "").strip()
        q = f"Task: {hint}\nWhat is the next manipulation step?" if hint else "What is the next manipulation step for the robot?"
        pairs.append((
            img_path,
            f"User: {q}\nAssistant: ",
            subtask.strip(),
        ))

    return pairs


class RoboticsVLMDataset:
    """In-memory index of `(image_path, prompt, target)` pairs with fast batching."""

    def __init__(
        self,
        jsonl_paths: list[str],
        stage: str = "sft",
        image_size: int = 224,
        max_text_len: int = 256,
        split: str = "train",
        val_frac: float = 0.1,
        seed: int = 42,
    ):
        self.image_size = image_size
        self.max_text_len = max_text_len
        self.enc = tiktoken.get_encoding("gpt2")
        self.eot = self.enc._special_tokens["<|endoftext|>"]

        # Load & split by image_path FIRST so no image leaks across train/val
        records = []
        for p in jsonl_paths:
            if not os.path.exists(p):
                continue
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            records.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue

        rng = random.Random(seed)
        rng.shuffle(records)
        n_val = max(1, int(len(records) * val_frac)) if len(records) >= 2 else 0
        chosen = records[:n_val] if split == "val" else records[n_val:]
        if not chosen:
            chosen = records

        self.pairs: list[tuple[str, str, str]] = []
        for rec in chosen:
            self.pairs.extend(expand_record_to_pairs(rec, stage=stage))

        if not self.pairs:
            raise ValueError(f"No valid VLM pairs loaded from {jsonl_paths} for stage={stage}, split={split}")

        self.rng = np.random.default_rng(seed + (100 if split == "val" else 0))

    def __len__(self) -> int:
        return len(self.pairs)

    def _encode_pair(self, prompt: str, target: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_ids = self.enc.encode_ordinary(prompt)
        t_ids = self.enc.encode_ordinary(target) + [self.eot]

        full = p_ids + t_ids
        # Truncate to max_text_len + 1 so input/target each have length max_text_len
        full = full[: self.max_text_len + 1]
        n = len(full)

        input_ids = np.full((self.max_text_len,), self.eot, dtype=np.int32)
        target_ids = np.full((self.max_text_len,), self.eot, dtype=np.int32)
        loss_mask = np.zeros((self.max_text_len,), dtype=np.float32)

        valid_len = max(0, n - 1)
        if valid_len > 0:
            input_ids[:valid_len] = full[:valid_len]
            target_ids[:valid_len] = full[1 : valid_len + 1]
            # Target token positions start at index len(p_ids) - 1 in shifted targets
            ans_start = max(0, len(p_ids) - 1)
            if ans_start < valid_len:
                loss_mask[ans_start:valid_len] = 1.0
        return input_ids, target_ids, loss_mask

    def _load_image(self, path):
        return load_image_for_siglip(path, self.image_size)

    def _indices(self, batch_size):
        return self.rng.integers(0, len(self.pairs), size=(batch_size,))

    def sample_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idxs = self._indices(batch_size)
        imgs, in_ids, tgt_ids, masks = [], [], [], []
        for i in idxs:
            img_path, prompt, target = self.pairs[int(i)]
            imgs.append(self._load_image(img_path))
            inp, tgt, m = self._encode_pair(prompt, target)
            in_ids.append(inp)
            tgt_ids.append(tgt)
            masks.append(m)
        return (
            np.stack(imgs, axis=0),
            np.stack(in_ids, axis=0),
            np.stack(tgt_ids, axis=0),
            np.stack(masks, axis=0),
        )
