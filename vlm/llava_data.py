"""Single-image LLaVA-Pretrain alignment directly from the public ZIP."""
import json
import random
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import tiktoken

from vlm.vlm_data import RoboticsVLMDataset, load_image_for_siglip

ANNOTATIONS = "blip_laion_cc_sbu_558k.json"


class LLaVAAlignment(RoboticsVLMDataset):
    """Reuse the trainer's shifted caption targets and answer-only loss mask."""

    @classmethod
    def splits(cls, root, image_size, max_text_len, seed, limit=None):
        root = Path(root)
        archive = ZipFile(root / "images.zip")
        try:
            with (root / ANNOTATIONS).open(encoding="utf-8") as f:
                records = json.load(f)
            rng = random.Random(seed)
            rng.shuffle(records)
            if limit is not None:
                if limit < 2:
                    raise ValueError("Need at least two images for train and validation")
                del records[limit:]
            # Some copies of the archive add a common folder above the image shards.
            first = records[0]["image"] if records else ""
            if not first:
                raise ValueError("Missing LLaVA image name")
            prefix = ""
            if first not in archive.NameToInfo:
                matches = [k for k in archive.NameToInfo if k.endswith("/" + first)]
                if len(matches) != 1:
                    raise ValueError(f"Cannot uniquely locate {first} in images.zip")
                prefix = matches[0][:-len(first)]
            groups = {}
            enc = tiktoken.get_encoding("gpt2")
            for rec in records:
                name = prefix + rec["image"]
                archive.getinfo(name)
                question, answer = rec["conversations"][:2]
                prompt = question["value"].replace("<image>", "").strip() or "Describe this image."
                caption = answer["value"].strip()
                if question["from"] != "human" or answer["from"] != "gpt" or not caption:
                    raise ValueError(f"Invalid caption pair for {name}")
                prompt = f"User: {prompt}\nAssistant: "
                if len(enc.encode_ordinary(prompt)) > max_text_len:
                    raise ValueError(f"Prompt leaves no supervised targets for {name}")
                groups.setdefault(name, []).append((name, prompt, caption))
            if len(groups) < 2:
                raise ValueError("Need distinct training and validation images")
            keys = list(groups)
            n_val = max(1, len(keys) // 100)
            return tuple(cls(archive, [pair for k in subset for pair in groups[k]],
                             image_size, max_text_len, seed + i)
                         for i, subset in enumerate((keys[n_val:], keys[:n_val])))
        except Exception:
            archive.close()
            raise

    def __init__(self, archive, pairs, image_size, max_text_len, seed):
        self.archive = archive
        self.pairs = pairs
        self.image_size = image_size
        self.max_text_len = max_text_len
        self.enc = tiktoken.get_encoding("gpt2")
        self.eot = self.enc.eot_token
        self.rng = np.random.default_rng(seed)
        self.order = iter(())

    def _load_image(self, name):
        return load_image_for_siglip(BytesIO(self.archive.read(name)), self.image_size)

    def _indices(self, batch_size):
        for _ in range(batch_size):
            idx = next(self.order, None)
            if idx is None:
                self.order = iter(self.rng.permutation(len(self)))
                idx = next(self.order)
            yield idx
