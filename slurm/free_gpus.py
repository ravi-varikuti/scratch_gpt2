"""Print truly FREE GPUs per GPU type in a Slurm partition (pass partition name as arg 1)."""
import re
import subprocess
import sys


def main():
    partition = sys.argv[1] if len(sys.argv) > 1 else "work1"
    out = subprocess.check_output(["scontrol", "show", "node", "-o"], universal_newlines=True)

    free_by_type = {}
    free_nodes = {}

    for line in out.splitlines():
        if partition not in line or any(s in line for s in ("DOWN", "DRAIN", "MAINT", "COMPLETING")):
            continue
        cfg = re.search(r"CfgTRES=.*gres/gpu:([a-z0-9_]+)=(\d+)", line)
        if not cfg:
            continue
        gtype, total = cfg.group(1), int(cfg.group(2))
        alloc = re.search(r"AllocTRES=.*gres/gpu(?::[a-z0-9_]+)?=(\d+)", line)
        used = int(alloc.group(1)) if alloc else 0
        avail = total - used
        if avail > 0:
            node = re.search(r"NodeName=(\S+)", line).group(1)
            free_by_type[gtype] = free_by_type.get(gtype, 0) + avail
            free_nodes.setdefault(gtype, []).append(f"{node}({avail}/{total})")

    if not free_by_type:
        print(f"No free GPUs in partition '{partition}' right now.")
        return

    print(f"Free GPUs in '{partition}':")
    for gtype, count in sorted(free_by_type.items()):
        sample = ", ".join(free_nodes[gtype][:6])
        more = f" +{len(free_nodes[gtype]) - 6} more" if len(free_nodes[gtype]) > 6 else ""
        print(f"  {gtype:10s}: {count:3d} free  [{sample}{more}]")


if __name__ == "__main__":
    main()
