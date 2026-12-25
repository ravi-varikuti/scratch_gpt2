"""Offline fixture smoke test (requires cached GPT-2 tokenizer)."""
import json
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from vlm.batches import training_batches
from vlm.llava_data import ANNOTATIONS, LLaVAAlignment


class TestAlignment(unittest.TestCase):
    def test_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = []
            with ZipFile(root / "images.zip", "w") as archive:
                for i in range(10):
                    name = f"00000/{i:05}.jpg"
                    buf = BytesIO()
                    Image.new("RGB", (32, 32), (25*i, 10, 0)).save(buf, format="JPEG")
                    archive.writestr("images/" + name, buf.getvalue())
                    records.append({"image": name, "conversations": [
                        {"from": "human", "value": "<image>\nDescribe this."},
                        {"from": "gpt", "value": "red square"}]})
            (root / ANNOTATIONS).write_text(json.dumps(records + records))
            train, val = LLaVAAlignment.splits(root, 64, 32, 0)
            with train.archive:
                self.assertFalse({p[0] for p in train.pairs} & {p[0] for p in val.pairs})
                self.assertEqual(sorted(train._indices(len(train))), list(range(len(train))))
                im, x, y, m = train.sample_batch(2)
                self.assertEqual(im.shape, (2, 64, 64, 3))
                self.assertTrue(np.max(abs(im)) <= 1)
                self.assertEqual(train.enc.decode(x[0,:np.argmax(m[0])+1].tolist()),
                                 "User: Describe this.\nAssistant: ")
                self.assertEqual(y[0,m[0]>0].tolist(), train.enc.encode("red square")+[train.eot])
            # Compare entire batches across epoch boundaries, including the final partial queue.
            sync, _ = LLaVAAlignment.splits(root, 64, 32, 0)
            parallel, _ = LLaVAAlignment.splits(root, 64, 32, 0)
            with sync.archive, parallel.archive, training_batches(sync, 3, 2, 7) as baseline, \
                    training_batches(parallel, 3, 2, 7, workers=4, prefetch=2) as async_batch:
                for _ in range(7):
                    for expected, actual in zip(baseline(), async_batch(), strict=True):
                        np.testing.assert_array_equal(expected, actual)
            with self.assertRaises(ValueError), training_batches(sync, 2, 1, 3, 2, 2) as closed:
                closed()  # Closed ZIP errors reach the training thread.

            cmd = [sys.executable, "-m", "vlm.train_vlm", "--llava_dir", tmp,
                            "--llava_limit", "10", "--random_siglip", "--no_wandb",
                            "--ckpt_dir", tmp, "--max_steps", "3", "--warmup_steps", "1",
                            "--batch_size", "2", "--grad_accum", "2", "--max_text_len", "32",
                            "--n_layers", "1", "--d_model", "64", "--hidden_dim", "128",
                            "--num_heads", "4", "--log_every", "1", "--val_every", "2",
                            "--val_batches", "1"]
            subprocess.run(cmd, check=True)
            self.assertTrue((root / "latest.pkl").is_file())
            report = root / "metrics.json"
            subprocess.run(cmd + ["--fixed_step_sweep", "--fixed_eval", "--llava_limit", "20",
                                  "--batch_size", "4", "--grad_accum", "1", "--val_batch_size", "2",
                                  "--loader_workers", "2", "--prefetch", "2",
                                  "--benchmark_json", str(report), "--benchmark_skip", "1",
                                  "--ckpt_dir", str(root / "bench")], check=True)
            metrics = json.loads(report.read_text())
            self.assertEqual([point["images"] for point in metrics["curve"]], [8, 12])
            self.assertEqual(metrics["effective"], 4)
            self.assertEqual(metrics["steps"], 3)
            self.assertEqual(metrics["timed_steps"], 2)
            self.assertGreater(metrics["images_s"], 0)
            self.assertTrue(np.isfinite(metrics["val_loss"]))
            self.assertFalse((root / "bench" / "latest.pkl").exists())

            epoch, _ = LLaVAAlignment.splits(root, 64, 32, 0)
            with epoch.archive, training_batches(epoch, 4, 1, 5, 2, 2, one_epoch=True) as take:
                counts = [int((take()[3].sum(axis=-1) > 0).sum()) for _ in range(5)]
                self.assertEqual(counts, [4, 4, 4, 4, 2])
                self.assertIsNone(next(epoch.order, None))

            epoch_cmd = cmd.copy()
            i = epoch_cmd.index("--llava_limit")
            del epoch_cmd[i:i+2]
            result = subprocess.run(epoch_cmd + ["--one_epoch", "--batch_size", "4", "--grad_accum", "1",
                                    "--val_batch_size", "2", "--learning_rate", "0.008",
                                    "--loader_workers", "2", "--prefetch", "2",
                                    "--ckpt_dir", str(root / "epoch")],
                                    check=True, stdout=subprocess.PIPE, text=True)
            self.assertIn("Epoch completed: 18 training pairs", result.stdout)
            self.assertIn("update     5 | loss", result.stdout)
            for name in ("best.pkl", "latest.pkl"):
                self.assertTrue((root / "epoch" / name).is_file())
