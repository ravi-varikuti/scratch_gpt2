"""Print transformer weak scaling and the largest measured FP32 communication payload."""
import json
from pathlib import Path
import sys


def summarize(folder):
    rows = sorted((json.loads(p.read_text()) for p in folder.glob("g[0-9]*.json")), key=lambda r: r["gpus"])
    if not rows:
        print("No completed runs yet.")
        return
    if len({(r["cpu_test"], r["train"]["params"], r["train"]["local_batch"],
             r["train"]["seq_len"], r["train"]["dtype"]) for r in rows}) != 1:
        raise ValueError("Incompatible workloads in the same folder")
    base = rows[0]["train"]["tokens_s"] if rows[0]["gpus"] == 2 else None
    print("CPU SMOKE TEST" if rows[0]["cpu_test"] else "V100 weak scaling, baseline 2 GPUs")
    print("GPUs    tokens/s   tok/s/GPU   speedup   efficiency   step_ms   p95_ms   matmul_ms")
    for row in rows:
        n, t = row["gpus"], row["train"]
        speed = f"{t['tokens_s']/base:.2f}x" if base else "-"
        efficiency = f"{200*t['tokens_s']/(base*n):.1f}%" if base else "-"
        print(f"{n:4} {t['tokens_s']:11,.0f} {t['tokens_s_gpu']:11,.0f} {speed:>9} "
              f"{efficiency:>12} {t['median_ms']:9.2f} {t['p95_ms']:8.2f} {row['matmul']['median_ms']:11.3f}")
    print("FP32 collectives, logical GB/s at largest common payload")
    size = max(set.intersection(*[{c["bytes"] for c in r["collectives"]} for r in rows]))
    print(f"GPUs  {size//1024} KiB    all-reduce    all-gather    reduce-scatter")
    for row in rows:
        by_op = {c["operation"]: c["logical_GB_s"] for c in row["collectives"] if c["bytes"] == size}
        print(f"{row['gpus']:4}             {by_op['all-reduce']:10.3f}    "
              f"{by_op['all-gather']:10.3f}    {by_op['reduce-scatter']:14.3f}")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
