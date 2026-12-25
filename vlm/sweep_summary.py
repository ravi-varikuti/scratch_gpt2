"""Compare equal-image validation losses and update counts at shared loss targets."""
from collections import defaultdict
import json
from pathlib import Path
import sys


def first_hit(trials, target):
    # Best observed time-to-target in optimizer updates across the LR grid.
    return min(((p["updates"], r["peak_lr"]) for r in trials for p in r["curve"]
                if p["val_loss"] <= target), default=None)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["effective"]].append(r)
    if not groups:
        print("No completed trials yet.")
        return
    print("batch    peak_lr   final_val   best_val  images/s")
    for batch, trials in sorted(groups.items()):
        best = min(trials, key=lambda r: r["val_loss"])
        for r in sorted(trials, key=lambda r: r["peak_lr"]):
            low = min(p["val_loss"] for p in r["curve"])
            print(f"{batch:5} {r['peak_lr']:10g} {r['val_loss']:11.5f} {low:10.5f} "
                  f"{r['images_s']:9.1f}", "*" if r is best else "")
    winner = min(rows, key=lambda r: r["val_loss"])
    print("* Lowest final loss per batch. Overall so far:", winner["effective"], winner["peak_lr"])
    focused = 16 in groups or any(r["peak_lr"] in (0.003, 0.006, 0.008, 0.012) for r in rows)
    batches = (16, 32, 64, 128) if focused else (32, 64, 128, 256, 512)
    rates = (0.003, 0.004, 0.006, 0.008, 0.012) if focused else (1e-4, 3e-4, 1e-3, 2e-3, 4e-3)
    fixed = rows[0].get("fixed_step_sweep", False)
    if fixed:
        batches = (16, 32, 64, 128, 256, 512)
        rates = (0.002, 0.004, 0.006, 0.008, 0.012)
        print(f"Fixed-step trials completed: {len(rows)}/30")
    if winner["peak_lr"] in (rates[0], rates[-1]):
        print("Winning LR is at the grid edge. Consider extending the sweep.")
    if not all(groups.get(b) for b in batches):
        print("Need results at all batch sizes for the scaling comparison.")
        return
    if any({r["peak_lr"] for r in groups[b]} != set(rates) for b in batches):
        print("Incomplete LR grid. Interpret comparisons cautiously.")
        if fixed:
            return
    unit, budgets = ("updates", (250, 500, 750)) if fixed else ("images", (8192, 16384, 24576))
    for budget in budgets:
        target = min(p["val_loss"] for r in groups[128] for p in r["curve"] if p[unit] == budget)
        print(f"Target {target:.5f} (best batch 128 at {budget} {unit})")
        print("batch   fastest_lr  updates   images  update_speedup_vs_half_batch")
        prev = None
        knee = None
        for batch, trials in sorted(groups.items()):
            hit = first_hit(trials, target)
            if hit is None:
                print(f"{batch:5}   target not reached")
                prev = None
                continue
            updates, lr = hit
            gain = prev / updates if prev else None
            if gain and gain < 1.5 and knee is None:
                knee = (batch // 2, batch)
            speedup = f"{gain:.2f}x" if gain else "-"
            print(f"{batch:5} {lr:12g} {updates:8} {batch * updates:8}  {speedup}")
            prev = updates
        print("First doubling below 1.5x update speedup (heuristic):", knee or "unresolved")


if __name__ == "__main__":
    summarize([json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("b*_lr*.json"))])
