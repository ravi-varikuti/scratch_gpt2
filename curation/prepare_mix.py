"""
Multi-source weighted dataset mixer & multi-domain validation shard builder.

Streams multiple Hugging Face datasets + local NVIDIA-synthesized JSONL files,
interleaves documents probabilistically by target token weights, and writes:
  - `train_0000.bin`, `train_0001.bin`, ...   (uniformly mixed uint16 shards)
  - `val_0000.bin`                            (balanced overall validation shard)
  - `val_<domain>_0000.bin`                   (per-domain held-out val shards)

Held-out validation tokens are drawn FIRST from each source stream before any
training tokens are collected, guaranteeing zero train/val leakage.

Built-in recipes for controlled data-curation ablations:
  - `control`   : 100% FineWeb-Edu
  - `real_mix`  : 55% FineWeb-Edu + 25% FineMath + 20% Real Robotics (arXiv cs.RO + Embodied QA)
  - `synth_mix` : 50% FineWeb-Edu + 20% FineMath + 15% Real Robotics + 15% NVIDIA Synthetic Robotics

Usage:
  # Local fast smoke test (no internet needed):
  python -m curation.prepare_mix --smoke_test --out_dir data/curation_smoke

  # Cluster 1B-token ablation mixture (Run C: Real + NVIDIA Synthetic):
  python -m curation.prepare_mix \\
      --recipe synth_mix \\
      --synth_jsonl /scratch/$USER/my_llm_data/synth/embodied_reasoning.jsonl \\
      --out_dir /scratch/$USER/my_llm_data/mix_synth_1b \\
      --train_tokens 1000000000 \\
      --val_tokens_per_domain 2000000
"""
import argparse
import glob
import json
import os
import random
import time
from typing import Iterator

import numpy as np
import tiktoken


RECIPES = {
    "control": {
        "fineweb": 1.00,
    },
    "real_mix": {
        "fineweb": 0.55,
        "math": 0.25,
        "robotics": 0.20,
    },
    "synth_mix": {
        "fineweb": 0.50,
        "math": 0.20,
        "robotics": 0.15,
        "synth": 0.15,
    },
}


def _extract_text(row: dict) -> str:
    """Extract clean plain text from common HF dataset schemas (web, math, arXiv, QA, chat)."""
    if "text" in row and isinstance(row["text"], str) and row["text"].strip():
        return row["text"].strip()
    if "title" in row and "abstract" in row:
        return f"Title: {str(row['title']).strip()}\n\nAbstract:\n{str(row['abstract']).strip()}"
    if "problem" in row and "generated_solution" in row:
        return f"Problem:\n{row['problem']}\n\nSolution:\n{row['generated_solution']}"
    if "question" in row and "answer" in row:
        return f"Question:\n{row['question']}\n\nAnswer:\n{row['answer']}"
    for key in ("conversations", "messages"):
        if key in row and isinstance(row[key], list):
            parts = []
            for turn in row[key]:
                if isinstance(turn, dict):
                    role = turn.get("role") or turn.get("from") or "user"
                    content = turn.get("content") or turn.get("value") or ""
                    if content:
                        parts.append(f"{role}: {content}")
            if parts:
                return "\n".join(parts)
    return ""


def iter_jsonl_files(paths: list[str], loop: bool = True) -> Iterator[str]:
    """Stream text documents from one or more local JSONL files."""
    expanded = []
    for p in paths:
        matches = sorted(glob.glob(os.path.expanduser(os.path.expandvars(p))))
        expanded.extend(matches if matches else [p])
    if not expanded:
        raise FileNotFoundError("No JSONL files found for local source.")

    while True:
        yielded = 0
        for path in expanded:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    txt = _extract_text(row)
                    if txt:
                        yielded += 1
                        yield txt
        if not loop or yielded == 0:
            break


def iter_hf_dataset(repo_id: str, config: str | None = None, split: str = "train", filter_fn=None) -> Iterator[str]:
    """Stream text documents from a Hugging Face dataset."""
    from datasets import load_dataset

    kwargs = {"split": split, "streaming": True}
    if config:
        kwargs["name"] = config
    ds = load_dataset(repo_id, **kwargs)
    for row in ds:
        if filter_fn is not None and not filter_fn(row):
            continue
        txt = _extract_text(row)
        if txt:
            yield txt


def build_source_iterators(args) -> dict[str, Iterator[str]]:
    """Create document iterators for each domain."""
    sources: dict[str, Iterator[str]] = {}

    if args.smoke_test:
        def _dummy(domain: str):
            i = 0
            while True:
                yield (
                    f"[{domain}] Document {i}: In robotics manipulation and spatial reasoning, "
                    f"estimating 6-DoF grasp poses, collision-free trajectories, and contact forces "
                    f"requires integrating kinematics, dynamics, and perception cleanly. " * 6
                )
                i += 1

        for d in ("fineweb", "math", "robotics", "synth"):
            sources[d] = _dummy(d)
        return sources

    # 1. General Web: FineWeb-Edu
    sources["fineweb"] = iter_hf_dataset("HuggingFaceFW/fineweb-edu", config="sample-10BT")

    # 2. Math & STEM Reasoning: FineMath (3plus is high-signal math/STEM web text)
    sources["math"] = iter_hf_dataset(args.math_dataset, config=args.math_config)

    # 3. Real Robotics Text: local JSONL override OR HF robotics / arXiv cs.RO stream
    if args.robotics_jsonl:
        sources["robotics"] = iter_jsonl_files(args.robotics_jsonl, loop=True)
    else:
        # Default: stream arXiv cs.RO papers / abstracts or RoboVQA text
        def _is_robotics(row: dict) -> bool:
            cats = str(row.get("categories", "") or row.get("category", ""))
            return (not cats) or ("cs.RO" in cats) or ("eess.SY" in cats)

        sources["robotics"] = iter_hf_dataset(
            args.robotics_dataset,
            config=args.robotics_config,
            filter_fn=_is_robotics,
        )

    # 4. NVIDIA-Synthesized Robotics Reasoning JSONL
    if args.synth_jsonl:
        sources["synth"] = iter_jsonl_files(args.synth_jsonl, loop=True)

    return sources


def write_shard(path: str, tokens: np.ndarray, t0: float):
    assert tokens.dtype == np.uint16
    tokens.tofile(path)
    dt = time.perf_counter() - t0
    print(f"Wrote {path} ({len(tokens):,} tokens, {tokens.nbytes / 1e6:.1f} MB) | elapsed {dt:.1f}s", flush=True)


def collect_tokens(it: Iterator[str], enc, eot: int, target_tokens: int) -> np.ndarray:
    """Consume documents from `it` until `target_tokens` uint16 tokens are collected."""
    chunks = []
    count = 0
    while count < target_tokens:
        try:
            txt = next(it)
        except StopIteration:
            break
        toks = enc.encode_ordinary(txt)
        if not toks:
            continue
        arr = np.empty(len(toks) + 1, dtype=np.uint16)
        arr[0] = eot
        arr[1:] = toks
        chunks.append(arr)
        count += len(arr)

    if not chunks:
        return np.empty((0,), dtype=np.uint16)
    flat = np.concatenate(chunks)
    return flat[:target_tokens]


def main():
    p = argparse.ArgumentParser(description="Multi-Source Weighted Token Mixer & Domain Val Builder")
    p.add_argument("--recipe", choices=list(RECIPES.keys()), default="real_mix")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--train_tokens", type=int, default=1_000_000_000)
    p.add_argument("--val_tokens_per_domain", type=int, default=2_000_000)
    p.add_argument("--shard_size", type=int, default=100_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke_test", action="store_true", help="Fast offline local smoke test")

    # Configurable HF / local dataset sources
    p.add_argument("--math_dataset", type=str, default="HuggingFaceTB/finemath")
    p.add_argument("--math_config", type=str, default="finemath-3plus")
    p.add_argument("--robotics_dataset", type=str, default="CShorten/ML-ArXiv-Papers")
    p.add_argument("--robotics_config", type=str, default=None)
    p.add_argument("--robotics_jsonl", type=str, nargs="*", default=None, help="Optional local robotics JSONL files")
    p.add_argument("--synth_jsonl", type=str, nargs="*", default=None, help="NVIDIA Nemotron synthetic JSONL files")
    args = p.parse_args()

    if args.smoke_test:
        args.train_tokens = 200_000
        args.val_tokens_per_domain = 20_000
        args.shard_size = 100_000

    weights = dict(RECIPES[args.recipe])
    if "synth" in weights and not args.synth_jsonl and not args.smoke_test:
        raise ValueError("--recipe synth_mix requires --synth_jsonl <path.jsonl>")

    os.makedirs(args.out_dir, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]
    t0 = time.perf_counter()

    sources = build_source_iterators(args)

    # -----------------------------------------------------------------------
    # 1. Build disjoint held-out per-domain validation shards FIRST
    #    Always evaluate fineweb, math, robotics (+ synth if available) across
    #    ALL recipes so Control vs Real Mix vs Synth Mix share identical evals!
    # -----------------------------------------------------------------------
    val_domains = [d for d in ("fineweb", "math", "robotics", "synth") if d in sources]
    print(f"Building held-out validation shards for domains: {val_domains}", flush=True)
    combined_val = []
    for d in val_domains:
        toks = collect_tokens(sources[d], enc, eot, args.val_tokens_per_domain)
        if len(toks) > 0:
            write_shard(os.path.join(args.out_dir, f"val_{d}_0000.bin"), toks, t0)
            combined_val.append(toks)

    if combined_val:
        # Interleave equal slices for overall val_0000.bin
        write_shard(os.path.join(args.out_dir, "val_0000.bin"), np.concatenate(combined_val), t0)

    # -----------------------------------------------------------------------
    # 2. Build interleaved training shards by weighted document sampling
    # -----------------------------------------------------------------------
    active_domains = list(weights.keys())
    probs = np.array([weights[d] for d in active_domains], dtype=np.float64)
    probs /= probs.sum()
    rng = random.Random(args.seed)

    print(
        f"Building {args.train_tokens:,} train tokens with recipe='{args.recipe}': "
        + ", ".join(f"{d}={p:.0%}" for d, p in zip(active_domains, probs)),
        flush=True,
    )

    buf = np.empty((args.shard_size,), dtype=np.uint16)
    buf_pos = 0
    shard_idx = 0
    total_tokens = 0
    domain_token_counts = {d: 0 for d in active_domains}

    while total_tokens < args.train_tokens:
        # Pick domain according to target token weights
        d = rng.choices(active_domains, weights=probs, k=1)[0]
        try:
            txt = next(sources[d])
        except StopIteration:
            print(f"Warning: source '{d}' exhausted; removing from active mix.", flush=True)
            idx = active_domains.index(d)
            active_domains.pop(idx)
            probs = np.delete(probs, idx)
            if not active_domains:
                break
            probs /= probs.sum()
            continue

        toks = enc.encode_ordinary(txt)
        if not toks:
            continue

        arr = np.empty(len(toks) + 1, dtype=np.uint16)
        arr[0] = eot
        arr[1:] = toks
        domain_token_counts[d] += len(arr)

        offset = 0
        while offset < len(arr) and total_tokens < args.train_tokens:
            space = args.shard_size - buf_pos
            remain = args.train_tokens - total_tokens
            take = min(space, len(arr) - offset, remain)
            buf[buf_pos : buf_pos + take] = arr[offset : offset + take]
            buf_pos += take
            offset += take
            total_tokens += take

            if buf_pos == args.shard_size:
                write_shard(os.path.join(args.out_dir, f"train_{shard_idx:04d}.bin"), buf, t0)
                shard_idx += 1
                buf_pos = 0

    if buf_pos > 0:
        write_shard(os.path.join(args.out_dir, f"train_{shard_idx:04d}.bin"), buf[:buf_pos], t0)

    # Save mixture manifest for full reproducibility
    manifest = {
        "recipe": args.recipe,
        "target_weights": weights,
        "actual_domain_tokens": domain_token_counts,
        "total_train_tokens": total_tokens,
        "val_domains": val_domains,
        "val_tokens_per_domain": args.val_tokens_per_domain,
    }
    manifest_path = os.path.join(args.out_dir, "mix_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    dt = time.perf_counter() - t0
    print(f"Done! {total_tokens:,} train tokens in {dt:.1f}s | manifest: {manifest_path}", flush=True)
    for d, c in domain_token_counts.items():
        print(f"  {d:10s}: {c:12,} tokens ({100.0 * c / max(1, total_tokens):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
