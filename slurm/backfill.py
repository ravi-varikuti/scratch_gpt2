"""Read-only Palmetto snapshot. Next visible event is not a backfill guarantee."""
import argparse
from datetime import datetime
import os
import re
import subprocess
import sys


def query(*args):
    return subprocess.check_output(args, universal_newlines=True,
                                   env=dict(os.environ, SLURM_TIME_FORMAT="standard"))


def fields(line):
    return dict(re.findall(r"(?:^|\s)(\w+)=([^\s]*)", line))


def expand(names):
    if "[" not in names:
        return names.split(",")
    return query("scontrol", "show", "hostnames", names).splitlines()


def date(text):
    try:
        return datetime.strptime(text.strip(), "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None


def snapshot(nodes, jobs, reservations, now, partition):
    rows = {}
    for line in nodes.splitlines():
        f = fields(line)
        if partition not in f.get("Partitions", "").split(","):
            continue
        cfg = f.get("CfgTRES", "")
        model = re.search(r"gres/gpu:(h100|h200)=(\d+)", cfg, re.I)
        if not model:
            continue
        allocated = dict(kv.split("=", 1) for kv in f.get("AllocTRES", "").split(",") if "=" in kv)
        total = int(model[2])
        used = int(allocated.get("gres/gpu", allocated.get("gres/gpu:" + model[1], 0)))
        state = f.get("State", "UNKNOWN")
        usable = state.split("+")[0] in ("IDLE", "MIXED", "ALLOCATED") and not any(
            flag in state for flag in ("DRAIN", "DOWN", "FAIL", "MAINT", "NOT_RESPONDING", "COMPLETING", "POWER"))
        rows[f["NodeName"]] = dict(gpu=model[1], total=total, free=total-used, usable=usable,
                                   state=state, events=[])

    def add(names, start, label):
        if not start or not names or names in ("(null)", "N/A", "None", "Unknown"):
            return
        targets = rows if names == "ALL" else expand(names)
        for node in targets:
            if node in rows:
                rows[node]["events"].append((start, label))

    for line in jobs.splitlines():
        parts = [s.strip() for s in line.split("|")]
        if len(parts) == 3:
            jid, start, names = parts
            add(names, date(start), "job " + jid)
    for line in reservations.splitlines():
        f = fields(line)
        end = date(f.get("EndTime", ""))
        if end and end <= now:
            continue
        add(f.get("Nodes"), date(f.get("StartTime", "")), "res " + f.get("ReservationName", "?"))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partition", default="work1")
    args = p.parse_args()
    nodes = query("scontrol", "show", "node", "-o")
    jobs = query("squeue", "-a", "--start", "-t", "PENDING", "-h", "-o", "%i|%S|%Y")
    try:
        reservations = query("scontrol", "show", "reservation", "-o")
    except subprocess.CalledProcessError:
        print("Reservation data unavailable", file=sys.stderr)
        reservations = ""
    now = datetime.now()
    rows = snapshot(nodes, jobs, reservations, now, args.partition)
    print(now.strftime("%Y-%m-%d %H:%M:%S"), args.partition)
    print("Node         GPU   Unalloc  State                 Until event  Next visible job/reservation")
    for node, r in sorted(rows.items()):
        when, label = min(r["events"]) if r["events"] else (None, "-")
        gap = "unknown"
        if when:
            minutes = int((when-now).total_seconds() // 60)
            gap = "%dh%02dm" % divmod(minutes, 60) if minutes > 0 else "due/active"
            label += when.strftime(" %m-%d %H:%M")
        if not r["usable"] or r["free"] <= 0:
            gap = "unavailable"
        print(f"{node:12} {r['gpu']:5} {r['free']:2}/{r['total']:<5} {r['state']:21} {gap:12} {label}")
    print("Events are node-wide hints only. Unknown = no visible plan. Check your job with sbatch --test-only.")


if __name__ == "__main__":
    main()
