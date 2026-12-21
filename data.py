import glob
import os
import numpy as np


class ShardedTokenLoader:
    """
    Zero-copy np.memmap loader for pre-tokenized uint16 .bin shards.

    Each call to `next_batch()` returns `(x, y)` of shape:
        (grad_accum_steps, local_micro_batch_size, seq_len) as int32 numpy arrays.

    In multi-host JAX (e.g. multi-node Slurm on Palmetto), pass
    `process_index=jax.process_index()` and `process_count=jax.process_count()`
    so every node reads a disjoint slice of the dataset stream.
    """

    def __init__(
        self,
        data_dir: str,
        split: str,
        seq_len: int,
        local_micro_batch_size: int,
        grad_accum_steps: int,
        seed: int = 0,
        process_index: int = 0,
        process_count: int = 1,
    ):
        self.shards = sorted(glob.glob(os.path.join(data_dir, f"{split}_*.bin")))
        if not self.shards:
            raise FileNotFoundError(f"No {split}_*.bin shards found in {data_dir}")

        self.seq_len = seq_len
        self.local_B = local_micro_batch_size
        self.grad_accum_steps = grad_accum_steps
        self.process_index = process_index
        self.process_count = process_count
        self.rng = np.random.default_rng(seed + process_index * 1000)

        self.shard_idx = process_index % len(self.shards)
        self._load_shard(self.shard_idx)

    def _load_shard(self, idx: int):
        self.tokens = np.memmap(self.shards[idx], dtype=np.uint16, mode="r")
        # Each host starts at a different offset inside the shard
        self.stride = self.grad_accum_steps * self.local_B * self.seq_len
        self.pos = self.process_index * self.stride

    def _advance_shard(self):
        self.shard_idx = (self.shard_idx + 1) % len(self.shards)
        self._load_shard(self.shard_idx)

    def next_batch(self):
        """Sequential streaming batch (preferred for real pretraining / 1-epoch runs)."""
        need = self.stride + 1
        if self.pos + need > len(self.tokens):
            if len(self.shards) > 1:
                self._advance_shard()
            else:
                # Tiny single-shard local dataset: wrap around cleanly
                self.pos = self.process_index * self.stride
                if self.pos + need > len(self.tokens):
                    return self.sample_random_batch()

        chunk = self.tokens[self.pos : self.pos + need].astype(np.int32)
        self.pos += self.stride * self.process_count

        x = chunk[:-1].reshape(self.grad_accum_steps, self.local_B, self.seq_len)
        y = chunk[1:].reshape(self.grad_accum_steps, self.local_B, self.seq_len)
        return x, y

    def sample_random_batch(self):
        """Random-offset batch (handy for validation or tiny single-shard datasets)."""
        max_start = len(self.tokens) - self.seq_len - 1
        n = self.grad_accum_steps * self.local_B
        starts = self.rng.integers(0, max_start, size=(n,))
        x = np.stack([self.tokens[s : s + self.seq_len] for s in starts]).astype(np.int32)
        y = np.stack([self.tokens[s + 1 : s + self.seq_len + 1] for s in starts]).astype(np.int32)
        return (
            x.reshape(self.grad_accum_steps, self.local_B, self.seq_len),
            y.reshape(self.grad_accum_steps, self.local_B, self.seq_len),
        )

    def state_dict(self) -> dict:
        """Serializable position + RNG state for exact checkpoint resume."""
        return {
            "shard_idx": (self.shard_idx - self.process_index) % len(self.shards),
            "base_pos": self.pos - self.process_index * self.stride,
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict):
        if not state:
            return
        self.shard_idx = (state["shard_idx"] + self.process_index) % len(self.shards)
        self._load_shard(self.shard_idx)
        self.pos = state["base_pos"] + self.process_index * self.stride
        if "rng_state" in state and self.process_index == 0:
            self.rng.bit_generator.state = state["rng_state"]
