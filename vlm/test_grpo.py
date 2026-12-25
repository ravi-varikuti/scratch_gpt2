"""End-to-end unit test for Pure-JAX Robotics Verifiable RL (`vlm.grpo`)."""
import io
import json
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import jax
from PIL import Image

from config import GPTConfig
from vlm.grpo import score_rollout
from vlm.siglip import SigLIPConfig
from vlm.vlm_model import VLMConfig, init_vlm_params


class TestGRPO(unittest.TestCase):
    def test_verifiable_rewards(self):
        # Exact point hit (both [x, y] and Molmo <point>x y</point>) -> 1.2
        self.assertAlmostEqual(score_rollout("object_ref", "[[500,500]]", "[[500,500]]"), 1.2, places=4)
        self.assertAlmostEqual(
            score_rollout("object_ref", "[<point>500 500</point>]", "[<point>500 500</point>]"),
            1.2,
            places=4,
        )
        self.assertGreater(
            score_rollout("object_ref", "[<point>520 500</point>]", "[<point>500 500</point>]"),
            score_rollout("object_ref", "[<point>900 900</point>]", "[<point>500 500</point>]"),
        )
        self.assertEqual(score_rollout("object_ref", "no coords", "[[500,500]]"), 0.0)
        # Box IoU
        self.assertAlmostEqual(score_rollout("affordance", "[100,100,300,300]", "[100,100,300,300]"), 1.2, places=4)
        # Trajectory
        self.assertAlmostEqual(score_rollout("trajectory", "[[100,100],[500,500]]", "[[100,100],[500,500]]"), 1.2, places=4)
        # 3D choice (exact '(A)' vs '(B)' extraction)
        self.assertEqual(score_rollout("refspatial", "(A) yes", "(A) yes"), 1.0)
        self.assertEqual(score_rollout("refspatial", "(B) no", "(A) yes"), 0.0)

    def test_grpo_rollout_and_update_end_to_end(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            llm_cfg = GPTConfig(
                seq_len=128, d_model=64, hidden_dim=192, num_heads=4, num_kv_heads=2, n_layers=2,
                dtype="bfloat16", use_rmsnorm=True, use_rope=True, use_swiglu=True, use_qk_norm=True,
            )
            vis_cfg = SigLIPConfig(
                image_size=64, patch_size=16, hidden_size=64, intermediate_size=128,
                num_heads=4, n_layers=2, dtype="bfloat16",
            )
            vlm_cfg = VLMConfig(llm=llm_cfg, vision=vis_cfg)
            params = init_vlm_params(jax.random.PRNGKey(0), vlm_cfg)
            ckpt = t / "sft_tiny.pkl"
            with ckpt.open("wb") as f:
                pickle.dump({"step": 10, "params": jax.device_get(params), "vlm_cfg": vlm_cfg}, f)

            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (120, 80, 200)).save(buf, format="JPEG")
            with ZipFile(t / "robopoint.zip", "w") as z:
                z.writestr("img0", buf.getvalue())

            rows = [
                {"source": "object_ref", "archive": "robopoint.zip", "image": "img0",
                 "conversations": [{"from": "human", "value": "Point to mug."}, {"from": "gpt", "value": "[[500,500]]"}]},
                {"source": "affordance", "archive": "robopoint.zip", "image": "img0",
                 "conversations": [{"from": "human", "value": "Box mug."}, {"from": "gpt", "value": "[200,200,600,600]"}]},
                {"source": "refspatial", "archive": "robopoint.zip", "image": "img0",
                 "conversations": [{"from": "human", "value": "A or B?"}, {"from": "gpt", "value": "A"}]},
            ]
            (t / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

            out_ckpt = t / "grpo_ckpt"
            cmd = [
                sys.executable, "-m", "vlm.grpo",
                "--vlm_ckpt", str(ckpt), "--sft_dir", str(t), "--ckpt_dir", str(out_ckpt),
                "--sources", "object_ref", "affordance", "refspatial",
                "--batch_size", "2", "--group_size", "4",
                "--max_prompt_len", "24", "--max_new_tokens", "12",
                "--max_steps", "3", "--warmup_steps", "1",
                "--log_every", "1", "--save_every", "3", "--no_wandb",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("step     3 |", res.stdout)
            self.assertTrue((out_ckpt / "latest.pkl").is_file())


if __name__ == "__main__":
    unittest.main()
