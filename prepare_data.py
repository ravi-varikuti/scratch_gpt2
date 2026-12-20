"""
Pre-tokenize text into flat uint16 binary shards (.bin) for fast np.memmap loading.

Why uint16?
GPT-2 vocab size is 50,257 (< 65,535), so uint16 cuts disk and RAM usage in half
compared to int32.

Usage:
  # Local smoke test (uses existing data.txt):
  python prepare_data.py --dataset local --out_dir data/local

  # On Palmetto /scratch (streams full FineWeb-Edu 10BT sample using Rust threads):
  python prepare_data.py --dataset fineweb_edu --out_dir /scratch/$USER/my_llm_data/fineweb_edu --max_tokens 0 --num_threads 16
"""
import argparse
import os
import time
import numpy as np
import tiktoken


def write_shard(path: str, tokens: np.ndarray, t0: float):
    assert tokens.dtype == np.uint16
    tokens.tofile(path)
    elapsed = time.perf_counter() - t0
    print(f"Wrote {path} ({len(tokens):,} tokens, {tokens.nbytes / 1e6:.1f} MB) | elapsed {elapsed:.1f}s", flush=True)


def prepare_local(input_path: str, out_dir: str):
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    enc = tiktoken.get_encoding("gpt2")
    ids = np.array(enc.encode_ordinary(text), dtype=np.uint16)

    split = int(0.9 * len(ids))
    write_shard(os.path.join(out_dir, "train_0000.bin"), ids[:split], t0)
    write_shard(os.path.join(out_dir, "val_0000.bin"), ids[split:], t0)


def prepare_fineweb_edu(out_dir: str, shard_size: int, max_tokens: int, num_threads: int, batch_docs: int = 2048):
    """
    Streams `HuggingFaceFW/fineweb-edu` (sample-10BT), tokenizes in parallel via
    tiktoken's Rust thread pool (`encode_ordinary_batch`), and writes uint16 shards:
      - val_0000.bin  (first shard, held out for validation)
      - train_0001.bin, train_0002.bin, ...
    """
    from datasets import load_dataset

    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    print(f"Streaming FineWeb-Edu (sample-10BT) with {num_threads} tokenizer threads...", flush=True)

    buf = np.empty((shard_size,), dtype=np.uint16)
    buf_pos = 0
    shard_idx = 0
    total_tokens = 0
    pending_texts = []

    def flush_batch(texts):
        nonlocal buf_pos, shard_idx, total_tokens
        token_lists = enc.encode_ordinary_batch(texts, num_threads=num_threads)
        # Flatten with <|endoftext|> separator between documents
        flat = []
        for toks in token_lists:
            flat.append(eot)
            flat.extend(toks)
        arr = np.array(flat, dtype=np.uint16)

        offset = 0
        while offset < len(arr):
            space = shard_size - buf_pos
            take = min(space, len(arr) - offset)
            buf[buf_pos : buf_pos + take] = arr[offset : offset + take]
            buf_pos += take
            offset += take
            total_tokens += take

            if buf_pos == shard_size:
                split = "val" if shard_idx == 0 else "train"
                write_shard(os.path.join(out_dir, f"{split}_{shard_idx:04d}.bin"), buf, t0)
                shard_idx += 1
                buf_pos = 0

            if max_tokens > 0 and total_tokens >= max_tokens:
                return True
        return False

    done = False
    for doc in ds:
        pending_texts.append(doc["text"])
        if len(pending_texts) >= batch_docs:
            done = flush_batch(pending_texts)
            pending_texts.clear()
            if done:
                break

    if not done and pending_texts:
        flush_batch(pending_texts)

    if buf_pos > 0:
        split = "val" if shard_idx == 0 else "train"
        write_shard(os.path.join(out_dir, f"{split}_{shard_idx:04d}.bin"), buf[:buf_pos], t0)

    elapsed = time.perf_counter() - t0
    print(f"Done! Total tokens: {total_tokens:,} in {elapsed/60:.1f} min ({total_tokens/max(elapsed,1e-6)/1e6:.2f}M tok/s)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["local", "fineweb_edu"], default="local")
    parser.add_argument("--input_path", type=str, default="data.txt")
    parser.add_argument("--out_dir", type=str, default="data/local")
    parser.add_argument("--shard_size", type=int, default=100_000_000)  # 100M tokens = 200 MB/shard
    parser.add_argument("--max_tokens", type=int, default=0, help="0 = full 10B sample")
    parser.add_argument("--num_threads", type=int, default=os.cpu_count() or 8)
    args = parser.parse_args()

    if args.dataset == "local":
        prepare_local(args.input_path, args.out_dir)
    else:
        prepare_fineweb_edu(args.out_dir, args.shard_size, args.max_tokens, args.num_threads)


if __name__ == "__main__":
    main()
