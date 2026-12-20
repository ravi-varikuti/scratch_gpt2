"""
Pre-tokenize text into flat uint16 binary shards (.bin) for fast np.memmap loading.

Why uint16?
GPT-2 vocab size is 50,257 (< 65,535), so uint16 cuts disk and RAM usage in half
compared to int32.

Usage:
  # Local smoke test (uses existing data.txt):
  python prepare_data.py --dataset local --out_dir data/local

  # On Palmetto /scratch (streams FineWeb-Edu 10BT sample):
  python prepare_data.py --dataset fineweb_edu --out_dir /scratch/$USER/my_llm_data/fineweb_edu --max_tokens 2000000000
"""
import argparse
import os
import numpy as np
import tiktoken


def write_shard(path: str, tokens: np.ndarray):
    assert tokens.dtype == np.uint16
    tokens.tofile(path)
    print(f"Wrote {path} ({len(tokens):,} tokens, {tokens.nbytes / 1e6:.1f} MB)")


def prepare_local(input_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    enc = tiktoken.get_encoding("gpt2")
    ids = np.array(enc.encode_ordinary(text), dtype=np.uint16)

    split = int(0.9 * len(ids))
    write_shard(os.path.join(out_dir, "train_0000.bin"), ids[:split])
    write_shard(os.path.join(out_dir, "val_0000.bin"), ids[split:])


def prepare_fineweb_edu(out_dir: str, shard_size: int, max_tokens: int):
    """
    Streams `HuggingFaceFW/fineweb-edu` (sample-10BT), tokenizes with GPT-2 BPE
    separated by <|endoftext|>, and writes fixed-size uint16 shards:
      - val_0000.bin  (first shard, held out for validation)
      - train_0001.bin, train_0002.bin, ...
    """
    from datasets import load_dataset

    os.makedirs(out_dir, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc._special_tokens["<|endoftext|>"]

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    buf = np.empty((shard_size,), dtype=np.uint16)
    buf_pos = 0
    shard_idx = 0
    total_tokens = 0

    for doc in ds:
        toks = [eot] + enc.encode_ordinary(doc["text"])
        arr = np.array(toks, dtype=np.uint16)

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
                write_shard(os.path.join(out_dir, f"{split}_{shard_idx:04d}.bin"), buf)
                shard_idx += 1
                buf_pos = 0

            if max_tokens > 0 and total_tokens >= max_tokens:
                break

        if max_tokens > 0 and total_tokens >= max_tokens:
            break

    if buf_pos > 0:
        split = "val" if shard_idx == 0 else "train"
        write_shard(os.path.join(out_dir, f"{split}_{shard_idx:04d}.bin"), buf[:buf_pos])

    print(f"Done! Total tokens written: {total_tokens:,}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["local", "fineweb_edu"], default="local")
    parser.add_argument("--input_path", type=str, default="data.txt")
    parser.add_argument("--out_dir", type=str, default="data/local")
    parser.add_argument("--shard_size", type=int, default=100_000_000)  # 100M tokens = 200 MB/shard
    parser.add_argument("--max_tokens", type=int, default=2_000_000_000)  # 0 = all 10B
    args = parser.parse_args()

    if args.dataset == "local":
        prepare_local(args.input_path, args.out_dir)
    else:
        prepare_fineweb_edu(args.out_dir, args.shard_size, args.max_tokens)


if __name__ == "__main__":
    main()
