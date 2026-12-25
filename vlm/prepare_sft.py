"""Download pinned public single-image SFT subsets and build ZIP-backed JSONL splits.

Run via slurm/prepare_sft.sbatch on scratch. No model, GPU or annotation service needed.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import tarfile
import time
from zipfile import ZipFile

from PIL import Image

# Dataset ID, immutable Hub revision and path filters. No planning videos or depth archives.
SOURCES = {
    "llava": [
        ("liuhaotian/LLaVA-Instruct-150K", "9d451dc7629cfe0469f6ae4432b765cd603d5fcb",
         ["llava_v1_5_mix665k.json"]),
        ("danasone/coco2017", "2e5331942f3d99a6f3f09591cdf4694abf2642e5", ["train2017.zip"]),
    ],
    "robopoint": [
        ("ChopinChen/Molmo2-ER-RoboPoint-parquet", "894bb6ec785f31cdbcebb3ef8ec212f85df70e42",
         ["shard_object_ref_*.parquet", "shard_region_ref_*.parquet"]),
    ],
    "trace": [
        ("VCG-EAI/TraceSpatial-Trace", "f433672a0979c94e5b5c87c2b931f7e463d4d470",
         ["data/droid/train-*.parquet"]),
    ],
    "share": [
        ("BAAI/ShareRobot", "3266d92902b038ce40e7fb8aac5bfd9287eb3e45",
         ["affordance/affordance.json", "affordance/images/*", "trajectory/trajectory.json",
          "trajectory/images/*"]),
    ],
    "refspatial": [
        ("JingkunAn/RefSpatial", "519a6fd43aee2d0ed1366776e50f9456d212f94f",
         ["3D/choice_qa.json", "3D/image/image.tar.gz"]),
    ],
}
CAPS = dict(llava=200000, object_ref=75000, region_ref=75000, trace=62000,
            affordance=6500, trajectory=6500, refspatial=75000)


# File counts at the pinned revisions, checked even for offline builds.
def check_files(root, source, pilot):
    expected = {"llava": [1, 1], "robopoint": [87, 80], "trace": [90],
                "share": [1, 6522, 1, 6870], "refspatial": [1, 1]}
    patterns = [p for _, _, filters in SOURCES[source] for p in filters]
    for pattern, count in zip(patterns, expected[source], strict=True):
        files = root.glob(pattern.replace("images/*", "images/**/*"))
        found = sum(1 for f in files if f.is_file() and f.stat().st_size)
        if found < (1 if pilot else count):
            raise ValueError(f"{source}: only {found} files for {pattern}, retry the download")


def download(root, source, pilot=False):
    from huggingface_hub import snapshot_download
    for repo, revision, patterns in SOURCES[source]:
        if pilot and source == "robopoint":
            patterns = [p.replace("*", "0000") for p in patterns]
        if pilot and source == "trace":
            patterns = ["data/droid/train-00000-000.parquet"]
        print("Downloading", repo, patterns, flush=True)
        for attempt in range(5):
            try:
                snapshot_download(repo_id=repo, revision=revision, repo_type="dataset",
                                  local_dir=str(root), allow_patterns=patterns, max_workers=4)
                break
            except Exception as exc:
                if attempt == 4:
                    raise
                print(f"{type(exc).__name__} fetching {repo}, retrying", flush=True)
                time.sleep(30 * 2**attempt)



def dialogue(turns):
    """Preserve context. The image is represented separately from the text."""
    result = []
    for i, t in enumerate(turns):
        role = t.get("from") or t.get("role")
        value = t.get("value") or t.get("content")
        if role not in (("human", "user") if i % 2 == 0 else ("gpt", "assistant")):
            return []
        if not isinstance(value, str):
            return []
        value = value.replace("<image>", "").strip()
        if not value:
            return []
        result.append({"from": "human" if i % 2 == 0 else "gpt", "value": value})
    return result if len(result) % 2 == 0 else []


def qa(question, answer):
    return dialogue([{"from": "human", "value": question}, {"from": "gpt", "value": answer}])


def share_dialogue(row, kind):
    meta = row["meta_data"]
    w, h = float(meta["original_width"]), float(meta["original_height"])
    def point(x, y):
        coords = [1000 * x / w, 1000 * y / h]
        if not all(math.isfinite(c) and -1 <= c <= 1001 for c in coords):
            raise ValueError("out of bounds")
        return [min(1000, max(0, round(c))) for c in coords]
    try:
        if kind == "affordance":
            box = row["affordance"]
            x, y = box["x"], box["y"]
            answer = point(x, y) + point(x + box["width"], y + box["height"])
            if answer[2] <= answer[0] or answer[3] <= answer[1]:
                return []
            request = "Locate the interaction region as [x_min, y_min, x_max, y_max]."
        else:
            answer = [point(*p) for p in (row.get("trajectory") or row.get("points") or [])]
            if len(answer) < 2:
                return []
            request = "Predict the ordered end-effector path as a list of [x, y] points."
    except (ValueError, ZeroDivisionError, TypeError):
        return []
    return qa(f"Task: {row['instruction']}\n{request} Use image coordinates from 0 to 1000.",
              json.dumps(answer, separators=(",", ":")))


def choose(rows, cap, rng):
    """Reservoir sample metadata before reading images."""
    pool = []
    for i, row in enumerate(rows):
        if i < cap:
            pool.append(row)
        else:
            j = rng.randrange(i + 1)
            if j < cap:
                pool[j] = row
    return pool


def annotations(path):
    import ijson
    with path.open("rb") as f:
        yield from ijson.items(f, "item", use_float=True)


def llava(root, cap, rng):
    candidates = ((str(r["image"]).split("coco/", 1)[-1], r["conversations"])
                  for r in annotations(root / "llava_v1_5_mix665k.json")
                  if str(r.get("image", "")).startswith(("coco/train2017/", "train2017/")))
    selected = choose(candidates, cap("llava"), rng)
    with ZipFile(root / "train2017.zip") as z:
        for name, turns in sorted(selected, key=lambda item: item[0]):
            yield "llava", name, name, dialogue(turns), z.read(name)


def share(root, cap, rng):
    for kind in ("affordance", "trajectory"):
        records = annotations(root / kind / (kind + ".json"))
        for row in choose(records, cap(kind), rng):
            name = row["image_path"]
            path = (root / kind / "images" / name).resolve()
            if (root / kind / "images").resolve() not in path.parents:
                raise ValueError("Unexpected ShareRobot image path")
            yield kind, name, str(Path(name).parent), share_dialogue(row, kind), path.read_bytes()


def refspatial(root, cap, rng):
    candidates = (r for r in annotations(root / "3D/choice_qa.json") if len(r["image"]) == 1)
    lookup = defaultdict(list)
    for row in choose(candidates, cap("refspatial"), rng):
        lookup[Path(row["image"][0]).name].append(row["conversations"])
    with tarfile.open(root / "3D/image/image.tar.gz", "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and name in lookup:
                raw = archive.extractfile(member).read()
                for turns in lookup.pop(name):
                    yield "refspatial", name, name.split("_")[0], dialogue(turns), raw
                if not lookup:
                    break
    if lookup:
        raise ValueError(f"RefSpatial missing {len(lookup)} image names, e.g. {next(iter(lookup))}")


def parquet(root, cap, rng, kind):
    import pyarrow.parquet as pq
    pattern = "data/droid/train-*.parquet" if kind == "trace" else f"shard_{kind}_*.parquet"
    paths = sorted(root.glob(pattern))
    total = sum(pq.ParquetFile(p).metadata.num_rows for p in paths)
    selected = set(rng.sample(range(total), min(total, cap(kind))))
    offset = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
            for j, row in enumerate(batch.to_pylist()):
                if offset + j not in selected:
                    continue
                if kind == "trace":
                    image = row["image"]
                    name = str(row["id"])
                    group = name.rsplit("__", 1)[0]
                    turns = qa(row["question"], row["answer"])
                else:
                    if len(row["images"]) != 1:
                        continue
                    image = row["images"][0]
                    name = str(row["sample_id"])
                    group = name
                    turns = dialogue(row["conversations"])
                raw = image["bytes"] if isinstance(image, dict) else image
                if not raw:
                    raise ValueError(f"Missing embedded image in {path} at {offset+j}")
                yield kind, name, group, turns, raw
            offset += len(batch)


def robopoint(root, cap, rng):
    for kind in ("object_ref", "region_ref"):
        yield from parquet(root, cap, rng, kind)


def trace(root, cap, rng):
    yield from parquet(root, cap, rng, "trace")


READERS = dict(llava=llava, share=share, refspatial=refspatial, robopoint=robopoint, trace=trace)


def build(root, out, source, limit=0):
    """Keep original image bytes. A source is reusable only after its completion marker."""
    out.mkdir(parents=True, exist_ok=True)
    marker = out / f"{source}.done.json"
    if marker.exists() and (out / f"{source}.zip").is_file() and (out / f"{source}.jsonl").is_file():
        return json.loads(marker.read_text())
    rng = random.Random(42)
    counts = Counter()
    rejects = Counter()
    seen = set()
    zip_path = out / f"{source}.zip"
    records = out / f"{source}.jsonl"
    expected = {"robopoint": ["object_ref", "region_ref"], "share": ["affordance", "trajectory"]}
    def cap(kind):
        return min(limit, CAPS[kind]) if limit else CAPS[kind]
    with ZipFile(zip_path, "w", allowZip64=True) as archive, records.open("w") as f:
        for kind, key, group, turns, raw in READERS[source](root, cap, rng):
            if not turns:
                rejects["invalid_dialogue_or_coordinates"] += 1
                continue
            digest = hashlib.sha256(raw).hexdigest()
            if digest not in seen:
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        im.load()
                except (OSError, ValueError, Image.DecompressionBombError):
                    rejects["bad_image"] += 1
                    continue
                archive.writestr(digest, raw)
                seen.add(digest)
            record = dict(source=kind, source_id=key, group=source + "/" + group,
                          archive=zip_path.name, image=digest, conversations=turns)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[kind] += 1
            if counts[kind] % 10000 == 0:
                print(kind, counts[kind], flush=True)
    if any(not counts[k] for k in expected.get(source, [source])):
        raise ValueError(f"{source}: empty subset, check schema. Rejected: {rejects}")
    stats = dict(counts=counts, rejects=rejects, unique_images=len(seen), upstream=SOURCES[source])
    marker.write_text(json.dumps(stats, indent=2))
    print(source, stats, flush=True)
    return stats


def split(out, sources):
    """Keep identical bytes and related frames together even when multiple sources overlap."""
    parents = {}
    def find(key):
        while key in parents and parents[key] != key:
            parents[key] = parents.get(parents[key], parents[key])
            key = parents[key]
        return key

    def rows():
        for source in sources:
            with (out / (source + ".jsonl")).open() as f:
                for line in f:
                    yield line, json.loads(line)

    # Link annotation groups sharing image bytes, including ShareRobot's two tasks.
    images = {}
    for _, row in rows():
        group = row["group"]
        previous = images.setdefault(row["image"], group)
        left, right = find(previous), find(group)
        if left != right:
            parents[max(left, right)] = min(left, right)
    counts = {"train": Counter(), "val": Counter()}
    with (out / "train.jsonl.tmp").open("w") as train, (out / "val.jsonl.tmp").open("w") as val:
        for line, row in rows():
            group = find(row["group"])
            is_val = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100 == 0
            counts["val" if is_val else "train"][row["source"]] += 1
            (val if is_val else train).write(line)
    for key in counts:
        os.replace(out / f"{key}.jsonl.tmp", out / f"{key}.jsonl")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument("--pilot", action="store_true", help="COCO, two RoboPoint shards and one DROID shard")
    parser.add_argument("--offline", action="store_true", help="Build from existing downloads")
    args = parser.parse_args()
    sources = ["llava", "robopoint", "trace"] if args.pilot else list(dict.fromkeys(args.sources))
    out = args.root / ("pilot" if args.pilot else "prepared")
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for source in sources:
        raw = args.root / "raw" / source
        if not all((out / f"{source}.{suffix}").is_file() for suffix in ("done.json", "zip", "jsonl")):
            if not args.offline:
                download(raw, source, args.pilot)
            check_files(raw, source, args.pilot)
        stats[source] = build(raw, out, source, limit=100 if args.pilot else 0)
    counts = split(out, sources)
    summary = dict(sources=stats, splits=counts, requested_caps=CAPS, pilot=args.pilot)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Prepared", out, json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main()
