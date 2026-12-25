"""
Multi-ZIP Multi-Turn Conversation Loader for Stage-2 Robotics Multimodal SFT.

Reads the prepared directory produced by `vlm/prepare_sft.py`:
  - `train.jsonl` / `val.jsonl`
  - `llava.zip`, `robopoint.zip`, `trace.zip`, `share.zip`, `refspatial.zip`, ...

Features:
  - Per-thread `ZipFile` cache (`threading.local()`) so `--loader_workers` decode
    JPEGs in parallel with zero seek-lock contention.
  - Multi-turn conversation encoding with assistant-only loss masking (`loss_mask=1`
    strictly on every `gpt`/`assistant` turn + EOT; `loss_mask=0` on `human` turns & pad).
  - Seamless handling of text-only reasoning rows (`archive=None, image=None`, e.g.,
    `embodied_think` Nemotron `<think>` traces) via neutral zero-image tensors.
  - Per-source validation grouping (`source_val_batches`) for W&B breakdown across
    `llava`, `object_ref`, `region_ref`, `trace`, `affordance`, `trajectory`,
    `refspatial`, and `embodied_think`.
"""
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import threading
from zipfile import ZipFile

import numpy as np
import tiktoken

from vlm.vlm_data import load_image_for_siglip


def encode_conversations(
    turns: list[dict],
    enc,
    eot: int,
    max_text_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode multi-turn `[human, gpt, human, gpt, ...]` into shifted `(input_ids, target_ids, loss_mask)`."""
    tokens: list[int] = []
    supervised: list[float] = []

    for i in range(0, len(turns) - 1, 2):
        q = str(turns[i].get("value", "")).strip()
        a = str(turns[i + 1].get("value", "")).strip()
        if not q or not a:
            continue
        prefix = "\n" if tokens else ""
        p_ids = enc.encode_ordinary(f"{prefix}User: {q}\nAssistant: ")
        a_ids = enc.encode_ordinary(a) + [eot]
        tokens.extend(p_ids)
        supervised.extend([0.0] * len(p_ids))
        tokens.extend(a_ids)
        supervised.extend([1.0] * len(a_ids))
        if len(tokens) >= max_text_len + 1:
            break

    tokens = tokens[: max_text_len + 1]
    supervised = supervised[: max_text_len + 1]

    input_ids = np.full((max_text_len,), eot, dtype=np.int32)
    target_ids = np.full((max_text_len,), eot, dtype=np.int32)
    loss_mask = np.zeros((max_text_len,), dtype=np.float32)

    valid_len = max(0, len(tokens) - 1)
    if valid_len > 0:
        input_ids[:valid_len] = tokens[:valid_len]
        target_ids[:valid_len] = tokens[1 : valid_len + 1]
        # Target at position t predicts token[t+1], so supervise using supervised[t+1]
        loss_mask[:valid_len] = supervised[1 : valid_len + 1]

    return input_ids, target_ids, loss_mask


class PreparedSFTDataset:
    """Multi-ZIP Stage-2 SFT dataset compatible with `vlm.batches.training_batches`."""

    @classmethod
    def splits(cls, sft_dir, image_size: int, max_text_len: int, seed: int = 0):
        root = Path(sft_dir)
        train_ds = cls(root, "train.jsonl", image_size, max_text_len, seed=seed)
        val_ds = cls(root, "val.jsonl", image_size, max_text_len, seed=seed + 1)
        return train_ds, val_ds

    def __init__(self, root: Path, manifest_name: str, image_size: int, max_text_len: int, seed: int = 0):
        self.root = Path(root)
        self.image_size = image_size
        self.max_text_len = max_text_len
        self.enc = tiktoken.get_encoding("gpt2")
        self.eot = self.enc.eot_token
        self.rng = np.random.default_rng(seed)
        self._local = threading.local()

        manifest = self.root / manifest_name
        if not manifest.is_file():
            raise FileNotFoundError(f"Missing SFT manifest: {manifest}")

        self.records: list[dict] = []
        self.by_source: dict[str, list[int]] = defaultdict(list)
        with manifest.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                idx = len(self.records)
                self.records.append(rec)
                self.by_source[rec.get("source", "unknown")].append(idx)

        if not self.records:
            raise ValueError(f"Empty SFT manifest: {manifest}")

        self.order = iter(())
        self._blank_image = np.zeros((image_size, image_size, 3), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.records)

    def _get_archive(self, archive_name: str) -> ZipFile:
        cache = getattr(self._local, "archives", None)
        if cache is None:
            cache = {}
            self._local.archives = cache
        z = cache.get(archive_name)
        if z is None:
            z = ZipFile(self.root / archive_name, "r")
            cache[archive_name] = z
        return z

    def _sample(self, index: int):
        rec = self.records[int(index)]
        archive_name = rec.get("archive")
        image_key = rec.get("image")
        if archive_name and image_key:
            raw = self._get_archive(archive_name).read(image_key)
            img = load_image_for_siglip(BytesIO(raw), self.image_size)
        else:
            img = self._blank_image.copy()
        inp, tgt, mask = encode_conversations(rec["conversations"], self.enc, self.eot, self.max_text_len)
        return img, inp, tgt, mask

    def _indices(self, batch_size: int):
        for _ in range(batch_size):
            idx = next(self.order, None)
            if idx is None:
                self.order = iter(self.rng.permutation(len(self)))
                idx = next(self.order)
            yield idx

    def sample_batch(self, batch_size: int, pool=None):
        indices = list(self._indices(batch_size))
        samples = (pool.map if pool is not None else map)(self._sample, indices)
        return tuple(np.stack(parts) for parts in zip(*samples))

    def sample_fixed_indices(self, indices: list[int], pool=None):
        samples = (pool.map if pool is not None else map)(self._sample, indices)
        return tuple(np.stack(parts) for parts in zip(*samples))

    def source_val_batches(self, batch_size: int, max_batches_per_source: int = 4) -> dict[str, list[tuple]]:
        """Pre-build deterministic per-source validation batches for clean W&B tracking."""
        out = {}
        for src, idxs in sorted(self.by_source.items()):
            take = idxs[: batch_size * max_batches_per_source]
            batches = []
            for start in range(0, len(take), batch_size):
                chunk = take[start : start + batch_size]
                if len(chunk) < batch_size:
                    # Pad final partial batch cleanly by repeating from start of source split
                    chunk = chunk + [idxs[k % len(idxs)] for k in range(batch_size - len(chunk))]
                batches.append(self.sample_fixed_indices(chunk))
            if batches:
                out[src] = batches
        return out
