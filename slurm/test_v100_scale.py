"""CPU-only checks for the V100 launch plan and scaling math."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from slurm.v100_summary import summarize


class TestScaling(unittest.TestCase):
    def test_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "slurm").mkdir()
            launcher = root / "slurm/submit_v100_scale.sh"
            shutil.copyfile(Path(__file__).with_name(launcher.name), launcher)
            mock = root / "sbatch"
            mock.write_text('#!/bin/bash\necho "$@" >> calls\nwc -l < calls\n')
            mock.chmod(0o700)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", PARALLEL="0", V100_GB="16")
            subprocess.run(["bash", str(launcher)], check=True, env=env, capture_output=True)
            calls = (root / "calls").read_text().splitlines()
            self.assertEqual(len(calls), 6)
            for i, (n, call) in enumerate(zip((2, 4, 8, 16, 32, 64), calls)):
                for option in (f"--nodes={n//2}", f"--ntasks={n//2}", f"--gpus=v100:{n}",
                               "--constraint=gpu_type_v100_16gb"):
                    self.assertIn(option, call.split())
                if i:
                    self.assertIn(f"--dependency=afterok:{i}", call.split())
                else:
                    self.assertNotIn("--dependency", call)
            env.update(PARALLEL="1", V100_GB="32")
            subprocess.run(["bash", str(launcher), "4", "8"], check=True, env=env, capture_output=True)
            for call in (root / "calls").read_text().splitlines()[6:]:
                self.assertNotIn("--dependency", call)
                self.assertIn("gpu_type_v100_32gb", call)

    def test_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for n, speed in [(2, 100), (64, 2400)]:
                row = dict(gpus=n, cpu_test=False, matmul=dict(median_ms=5),
                           collectives=[dict(bytes=4096, logical_GB_s=1, operation=op)
                                        for op in ("all-reduce", "all-gather", "reduce-scatter")],
                           train=dict(params=100, local_batch=4, seq_len=512, dtype="float16",
                                      tokens_s=speed, tokens_s_gpu=speed/n, median_ms=1, p95_ms=2))
                (folder / f"g{n}.json").write_text(json.dumps(row))
            with contextlib.redirect_stdout(io.StringIO()) as f:
                summarize(folder)
            self.assertIn("24.00x", f.getvalue())
            self.assertIn("75.0%", f.getvalue())
