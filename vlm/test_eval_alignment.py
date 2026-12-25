"""Small offline evaluation checks. Requires the cached GPT-2 tokenizer."""
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from zipfile import ZipFile

import jax
import numpy as np
from PIL import Image
import tiktoken

from config import GPTConfig
from vlm.eval_alignment import generate, held_out_indices, summarize
from vlm.llava_data import ANNOTATIONS, LLaVAAlignment
from vlm.siglip import SigLIPConfig
from vlm.train_vlm import save_vlm_ckpt
from vlm.vlm_model import VLMConfig, init_vlm_params


class AlignmentEvalTest(unittest.TestCase):
    def test_metrics(self):
        result = summarize([dict(tokens=1, matched=1., shuffled=3., gray=2.),
                            dict(tokens=3, matched=5., shuffled=4., gray=7.)])
        self.assertEqual(result["matched_loss"], 1.5)
        self.assertEqual(result["shuffled_gap"], 0.25)
        self.assertEqual(result["matched_win_pct"], 50.)

    def test_prompt_only(self):
        enc = tiktoken.get_encoding("gpt2")
        data = SimpleNamespace(enc=enc, eot=enc.eot_token, max_text_len=16)
        prompts = ["A", "A much longer prompt"]
        def predict(params, images, ids, pos):
            for i, p in enumerate(prompts):
                self.assertTrue((ids[i, pos[i]+1:] == data.eot).all())
            return [enc.encode(" cat")[0] if pos[0] == 0 else data.eot, data.eot]
        self.assertEqual(generate(predict, None, data, np.zeros(2), prompts, 4), [" cat", ""])

    def test_selection_duplicates(self):
        val = LLaVAAlignment(None, [(x, "", "") for x in "abbacde"], 32, 32, 0)
        val._indices = range
        self.assertEqual(held_out_indices(val, 2), [4, 5, 6])

    def test_checkpoint_to_gallery(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = []
            with ZipFile(root / "images.zip", "w") as archive:
                for i in range(400):
                    buf = io.BytesIO()
                    Image.new("RGB", (32, 32), (i % 256, i // 2, 10)).save(buf, format="JPEG")
                    name = f"{i}.jpg"
                    archive.writestr(name, buf.getvalue())
                    records.append({"image": name, "conversations": [
                        {"from": "human", "value": "<image>\nDescribe."},
                        {"from": "gpt", "value": "A <red> square."}]})
            (root / ANNOTATIONS).write_text(json.dumps(records))
            cfg = VLMConfig(GPTConfig(d_model=32, hidden_dim=64, num_heads=2, n_layers=1),
                            SigLIPConfig(image_size=32, patch_size=16, hidden_size=32,
                                         intermediate_size=64, num_heads=2, n_layers=1, dtype="float32"))
            params = init_vlm_params(jax.random.PRNGKey(0), cfg)
            save_vlm_ckpt(str(root / "best.pkl"), 10, params, None, cfg)
            _, val = LLaVAAlignment.splits(root, 32, 32, 0)
            with val.archive:
                excluded = val.pairs[next(val._indices(1))][0]
            subprocess.run([sys.executable, "-m", "vlm.eval_alignment",
                            "--checkpoint", str(root / "best.pkl"), "--llava_dir", tmp,
                            "--out", tmp, "--selection_count", "1", "--max_text_len", "32",
                            "--batch_size", "2", "--max_new_tokens", "3", "--captions", "2"], check=True)
            stats = json.loads((root / "metrics.json").read_text())["metrics"]
            rows = [json.loads(line) for line in (root / "scores.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 3)
            self.assertEqual(stats["images"], 3)
            self.assertNotIn(excluded, [r["image"] for r in rows])
            self.assertTrue(all(r["image"] != r["shuffled_image"] for r in rows))
            self.assertEqual(len((root / "captions.jsonl").read_text().splitlines()), 2)
            self.assertIn("&lt;red&gt;", (root / "captions.html").read_text())
