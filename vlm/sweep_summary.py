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
    if winner["peak_lr"] in (1e-4, 4e-3):
        print("Winning LR is at the grid edge. Consider extending the sweep.")
    if not all(groups.get(b) for b in (32, 64, 128, 256, 512)):
        print("Need results at all five batch sizes for the scaling comparison.")
        return
    if len(rows) != 25:
        print("Incomplete LR grid. Interpret comparisons cautiously.")
    for images in (8192, 16384, 24576):
        target = min(p["val_loss"] for r in groups[128] for p in r["curve"] if p["images"] == images)
        print(f"Target {target:.5f} (best batch 128 at {images} images)")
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
