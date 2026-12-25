"""Unit tests for multi-ZIP Stage-2 SFT loader (`vlm.sft_data`) and `--sft_dir` training."""
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from PIL import Image
import tiktoken

from vlm.sft_data import PreparedSFTDataset, encode_conversations


def _jpeg_bytes(seed: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (seed * 37 % 256, seed * 73 % 256, 120)).save(buf, format="JPEG")
    return buf.getvalue()


class TestSFTData(unittest.TestCase):
    def test_multiturn_assistant_only_mask(self):
        enc = tiktoken.get_encoding("gpt2")
        turns = [
            {"from": "human", "value": "Where is the bolt?"},
            {"from": "gpt", "value": "[420,615]"},
            {"from": "human", "value": "Next step?"},
            {"from": "gpt", "value": "<think>Clear path.</think> Grasp bolt."},
        ]
        inp, tgt, mask = encode_conversations(turns, enc, enc.eot_token, max_text_len=64)
        self.assertEqual(inp.shape, (64,))
        self.assertGreater(mask.sum(), 5.0)
        # First human prompt tokens must be masked out
        self.assertEqual(mask[0], 0.0)
        self.assertEqual(mask[1], 0.0)

    def test_sft_dir_end_to_end(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ZipFile(root / "robopoint.zip", "w") as z:
                for i in range(6):
                    z.writestr(f"img{i}", _jpeg_bytes(i))

            def make_rows(n, offset=0):
                rows = []
                for i in range(n):
                    rows.append({
                        "source": "object_ref",
                        "source_id": f"r{offset+i}",
                        "group": f"g{offset+i}",
                        "archive": "robopoint.zip",
                        "image": f"img{(offset+i)%6}",
                        "conversations": [
                            {"from": "human", "value": "Point to the mug. Use image coordinates from 0 to 1000."},
                            {"from": "gpt", "value": "[[420,615]]"},
                        ],
                    })
                # Include text-only embodied <think> row (archive=None, image=None)
                rows.append({
                    "source": "embodied_think",
                    "source_id": f"e{offset}",
                    "group": f"ge{offset}",
                    "archive": None,
                    "image": None,
                    "conversations": [
                        {"from": "human", "value": "Pick up the M4 bolt at (0.4, 0.1, 0.05) m."},
                        {"from": "gpt", "value": "<think>Clear overhead approach.</think> Grasp bolt."},
                    ],
                })
                return rows

            (root / "train.jsonl").write_text("\n".join(json.dumps(r) for r in make_rows(8, 0)) + "\n")
            (root / "val.jsonl").write_text("\n".join(json.dumps(r) for r in make_rows(4, 100)) + "\n")

            tr, va = PreparedSFTDataset.splits(root, image_size=64, max_text_len=64, seed=0)
            self.assertEqual(len(tr), 9)
            self.assertEqual(len(va), 5)
            src_val = va.source_val_batches(batch_size=2, max_batches_per_source=2)
            self.assertEqual(sorted(src_val.keys()), ["embodied_think", "object_ref"])

            # End-to-end tiny GPU/CPU training smoke test via CLI
            ckpt_dir = root / "ckpt"
            cmd = [
                sys.executable, "-m", "vlm.train_vlm",
                "--stage", "sft", "--random_siglip",
                "--sft_dir", str(root), "--ckpt_dir", str(ckpt_dir),
                "--dtype", "bfloat16", "--n_layers", "2", "--d_model", "64",
                "--hidden_dim", "192", "--num_heads", "4", "--num_kv_heads", "2",
                "--batch_size", "2", "--grad_accum", "1", "--max_text_len", "64",
                "--one_epoch", "--val_every", "2", "--val_batches", "1",
                "--loader_workers", "2", "--prefetch", "2", "--no_wandb",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("per-source:", res.stdout)
            self.assertTrue((ckpt_dir / "latest.pkl").is_file())
            self.assertTrue((ckpt_dir / "best.pkl").is_file())


if __name__ == "__main__":
    unittest.main()
