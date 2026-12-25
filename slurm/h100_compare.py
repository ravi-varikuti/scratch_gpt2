"""Measure one or eight H100s against the 64-V100 training benchmark."""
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


def projections(reference, single):
    """Efficiency is a sensitivity assumption, not a measured NCCL result."""
    scenarios = []
    for efficiency in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        tps = 8 * single * efficiency
        scenarios.append(dict(efficiency=efficiency, tokens_s=tps, hours_10B=1e10/tps/3600,
                              speedup=tps/reference, minutes_saved=(1e10/reference-1e10/tps)/60))
    return dict(v100_tokens_s=reference, v100_10B_hours=1e10/reference/3600,
                break_even_efficiency=reference/(8*single), scenarios=scenarios)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument("--single", action="store_true", help="Measure one H100 and estimate eight")
    args = parser.parse_args()
    ref = baseline(args.baseline)
    devices = jax.local_devices()
    count = 1 if args.single else 8
    if len(devices) != count or any("H100" not in dev.device_kind for dev in devices):
        raise RuntimeError(f"Expected one node with {count} H100 GPUs, found {devices}")
    mesh = Mesh(np.array(devices), ("rank",))
    t = training(mesh, 0, count, False, replay_v100=True, optimized=args.optimized)
    if (t["params"], t["global_batch"], t["seq_len"]) != (114151680, 32 * count, 512):
        raise ValueError("Workload changed since the V100 benchmark")
    result = (projections if args.single else comparison)(ref, t["tokens_s"])
    args.out.write_text(json.dumps(dict(measured_gpus=count, train=t, comparison=result, device=devices[0].device_kind,
                                        optimized=args.optimized, jax=jax.__version__), indent=2, allow_nan=False))
    if args.single:
        print(f"Measured 1 H100: {t['tokens_s']:,.0f} tokens/s, {t['mean_ms']:.2f} ms/update")
        print(f"64 V100 baseline: {ref:,.0f} tokens/s, projected {result['v100_10B_hours']:.2f} h/10B")
        print(f"Break-even 8-GPU efficiency: {result['break_even_efficiency']:.1%}")
        print("8 H100 estimates, 256 sequences/update, synthetic training only")
        print("assumed_eff   tokens/sec   10B_hours  speedup_vs_V100   minutes_saved")
        for p in result["scenarios"]:
            print(f"{p['efficiency']:11.0%} {p['tokens_s']:12,.0f} {p['hours_10B']:10.2f} "
                  f"{p['speedup']:15.2f}x {p['minutes_saved']:14.1f}")
        return
    print(f"Measured 30 updates: 64 V100 {30*131072/ref:.3f}s | 8 H100 {t['measured_s']:.3f}s")
    print(f"Projected 10B tokens: 64 V100 {result['v100_10B_hours']:.3f}h | "
          f"8 H100 {result['h100_10B_hours']:.3f}h")
    print(f"H100 speedup {result['h100_speedup']:.3f}x | "
          f"H100 minutes saved at 10B (negative = slower): {result['minutes_saved_10B']:.1f}")


if __name__ == "__main__":
    main()
