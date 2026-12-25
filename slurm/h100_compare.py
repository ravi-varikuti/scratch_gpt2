"""Compare one eight-H100 node to the user's 64-V100 training measurement."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np
from jax.sharding import Mesh

from slurm.v100_scale import training


def baseline(path):
    if path is None:
        return 725984.0  # Rounded tokens/s from the original g64 summary.
    row = json.loads(path.read_text())
    t = row["train"]
    if (row["cpu_test"] or row["gpus"] != 64 or "V100" not in row["device"]
            or t["skipped"] or t["dtype"] != "float16" or t["params"] != 114151680
            or t["seq_len"] != 512 or t["global_batch"] != 256 or t["steps"] != 30):
        raise ValueError("Expected a successful 64-V100 FP16 run with batch 256, length 512")
    return t["tokens_s"]


def comparison(reference, measured):
    return dict(v100_tokens_s=reference, h100_tokens_s=measured,
                v100_10B_hours=1e10/reference/3600, h100_10B_hours=1e10/measured/3600,
                h100_speedup=measured/reference, minutes_saved_10B=(1e10/reference-1e10/measured)/60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--optimized", action="store_true")
    args = parser.parse_args()
    ref = baseline(args.baseline)
    devices = jax.local_devices()
    if len(devices) != 8 or any("H100" not in dev.device_kind for dev in devices):
        raise RuntimeError(f"Expected one node with eight H100s, found {devices}")
    mesh = Mesh(np.array(devices), ("rank",))
    t = training(mesh, 0, 8, False, replay_v100=True, optimized=args.optimized)
    if (t["params"], t["global_batch"], t["seq_len"]) != (114151680, 256, 512):
        raise ValueError("Workload changed since the V100 benchmark")
    result = comparison(ref, t["tokens_s"])
    args.out.write_text(json.dumps(dict(train=t, comparison=result, device=devices[0].device_kind,
                                        optimized=args.optimized, jax=jax.__version__), indent=2, allow_nan=False))
    print(f"Measured 30 updates: 64 V100 {30*131072/ref:.3f}s | 8 H100 {t['measured_s']:.3f}s")
    print(f"Projected 10B tokens: 64 V100 {result['v100_10B_hours']:.3f}h | "
          f"8 H100 {result['h100_10B_hours']:.3f}h")
    print(f"H100 speedup {result['h100_speedup']:.3f}x | "
          f"H100 minutes saved at 10B (negative = slower): {result['minutes_saved_10B']:.1f}")


if __name__ == "__main__":
    main()
