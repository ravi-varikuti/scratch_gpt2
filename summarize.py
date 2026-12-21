"""
General W&B experiment summarizer — works locally for any past or future suite.

Usage:
  # List all W&B groups & run counts:
  python summarize.py

  # Print sorted Markdown leaderboard for a group:
  python summarize.py --group isoflop_c3_3e17

  # Export a group to CSV for plotting:
  python summarize.py --group mup_transfer --csv mup_results.csv
"""
import argparse
import csv
from collections import Counter
import wandb


def main():
    p = argparse.ArgumentParser(description="Summarize W&B pretraining runs")
    p.add_argument("--project", type=str, default="jax-gpt-ablations")
    p.add_argument("--entity", type=str, default=None, help="Optional W&B entity (defaults to logged-in user)")
    p.add_argument("--group", type=str, default=None, help="Filter to a specific W&B group (omit to list groups)")
    p.add_argument("--csv", type=str, default=None, help="Optional CSV output path")
    args = p.parse_args()

    api = wandb.Api()
    path = f"{args.entity}/{args.project}" if args.entity else args.project

    if args.group is None:
        runs = api.runs(path)
        counts = Counter(r.group or "(ungrouped)" for r in runs)
        print(f"Project: {path} ({sum(counts.values())} total runs)\n")
        print("| W&B Group | Runs |")
        print("| :--- | :---: |")
        for grp, cnt in sorted(counts.items()):
            print(f"| `{grp}` | {cnt} |")
        print("\nRun `python summarize.py --group <group>` to see the leaderboard.")
        return

    filters = {"group": args.group} if args.group != "(ungrouped)" else {"group": None}
    runs = list(api.runs(path, filters=filters))
    if not runs:
        print(f"No runs found in {path} for group='{args.group}'.")
        return

    rows = []
    for r in runs:
        s = r.summary
        cfg_t = r.config.get("train", {})
        val_loss = s.get("val/loss")
        rows.append({
            "run": r.name,
            "state": r.state,
            "step": s.get("_step", 0),
            "non_emb_M": (r.config.get("non_emb_params") or 0) / 1e6,
            "lr": cfg_t.get("learning_rate"),
            "tokens_M": (s.get("tokens_seen") or 0) / 1e6,
            "flops": s.get("flops") or 0.0,
            "val_loss": val_loss if val_loss is not None else float("inf"),
            "tok_s": s.get("perf/tokens_per_sec") or 0.0,
        })

    rows.sort(key=lambda x: x["val_loss"])

    print(f"### W&B Group: `{args.group}` ({len(rows)} runs)\n")
    print("| Run | State | Step | Non-Emb | LR | Tokens | `val_loss` | `tok/s` |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in rows:
        vl = f"{row['val_loss']:.4f}" if row["val_loss"] < float("inf") else "—"
        lr_str = f"{row['lr']:.1e}" if row["lr"] is not None else "—"
        ne_str = f"{row['non_emb_M']:.1f}M" if row["non_emb_M"] > 0 else "—"
        print(
            f"| `{row['run']}` | {row['state']} | {row['step']} | {ne_str} | "
            f"{lr_str} | {row['tokens_M']:.0f}M | **`{vl}`** | {row['tok_s']:,.0f} |"
        )

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nExported CSV -> {args.csv}")


if __name__ == "__main__":
    main()
