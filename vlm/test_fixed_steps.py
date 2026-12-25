"""Check the actual array script without a cluster, network or training data."""
import itertools
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from vlm.vlm_model import build_vlm_optimizer

RATES = (0.002, 0.004, 0.006, 0.008, 0.012)


class FixedStepTest(unittest.TestCase):
    def test_full_schedule(self):
        for peak in RATES:
            _, schedule = build_vlm_optimizer("align", peak, 1000, 50, update_schedule=True)
            lr = np.asarray(jax.vmap(schedule)(jnp.arange(1000)))
            np.testing.assert_allclose(lr[[0, 49, 524, 999]], peak * np.array([.02, 1, .55, .1]),
                                       rtol=1e-5)
            self.assertTrue(np.all(np.diff(lr[:50]) > 0))
            self.assertTrue(np.all(np.diff(lr[49:]) < 0))

    def test_array(self):
        script = Path(__file__).resolve().parents[1] / "slurm/llava_fixed_steps.sbatch"
        self.assertIn("#SBATCH --array=0-29", script.read_text().splitlines())
        harness = """
        module() { :; }
        conda() { pwd; }
        python() { if [[ $2 == vlm.train_vlm ]]; then printf '%s\n' "$@" > args; fi; }
        source "$1" "$1"
        """
        settings, outputs = set(), set()
        with tempfile.TemporaryDirectory() as tmp:
            init = Path(tmp) / "etc/profile.d/conda.sh"
            init.parent.mkdir(parents=True)
            init.touch()
            for i in range(30):
                subprocess.run(["bash", "-c", harness, "test", str(script)], cwd=tmp,
                               env={**os.environ, "SLURM_ARRAY_JOB_ID": "123",
                                    "SLURM_ARRAY_TASK_ID": str(i)}, check=True, capture_output=True)
                args = (Path(tmp) / "args").read_text().splitlines()
                def arg(key):
                    return args[args.index("--" + key) + 1]
                self.assertNotIn("--llava_limit", args)
                self.assertIn("--fixed_eval", args)
                self.assertIn("--fixed_step_sweep", args)
                self.assertEqual(arg("wandb_group"), "llava-fixed-123")
                self.assertEqual(arg("max_steps"), "1000")
                self.assertEqual(arg("warmup_steps"), "50")
                self.assertEqual(arg("val_every"), "50")
                micro = int(arg("batch_size"))
                self.assertEqual(arg("grad_accum"), "1")
                self.assertEqual(arg("val_batch_size"), "16")
                self.assertEqual(int(arg("val_batch_size")) * int(arg("val_batches")), 384)
                settings.add((micro * int(arg("grad_accum")), float(arg("learning_rate"))))
                outputs.add(arg("benchmark_json"))
        self.assertEqual(len(outputs), 30)
        self.assertEqual(settings, set(itertools.product((16, 32, 64, 128, 256, 512), RATES)))
