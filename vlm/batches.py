"""Bounded host-side prefetch. Only the training thread touches JAX."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

import numpy as np


@contextmanager
def training_batches(dataset, batch_size, grad_accum, steps, workers=0, prefetch=0, one_epoch=False):
    """Yield a callable returning one optimizer step of ordered NumPy microbatches.

    A single producer owns the sampler. Decoder threads share the read-only ZIP
    index, but decode independent JPEG buffers. Zero workers uses serial decoding.
    """
    if workers < 0 or prefetch < 0:
        raise ValueError("workers and prefetch must be nonnegative")
    if one_epoch and (grad_accum != 1 or steps != (len(dataset) + batch_size - 1) // batch_size):
        raise ValueError("One epoch requires native batches and the exact step count")
    remaining_pairs = len(dataset) if one_epoch else None
    with ExitStack() as stack:
        pool = None
        if workers:
            pool = stack.enter_context(ThreadPoolExecutor(workers, thread_name_prefix="decode"))

        def load_step():
            nonlocal remaining_pairs
            if remaining_pairs is not None:
                size = min(remaining_pairs, batch_size)
                remaining_pairs -= size
                batch = dataset.sample_batch(size, pool)
                # Pad only the final batch, including a zero loss mask, to keep JIT shapes fixed.
                if size < batch_size:
                    batch = tuple(np.pad(a, [(0, batch_size - size)] + [(0, 0)] * (a.ndim - 1))
                                  for a in batch)
                return tuple(a[None] for a in batch)
            batches = [dataset.sample_batch(batch_size, pool) for _ in range(grad_accum)]
            return tuple(np.stack(parts) for parts in zip(*batches))

        if not prefetch:
            yield load_step
            return

        # Close the producer before its decoder pool, including on training errors.
        producer = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="prefetch"))
        pending = deque(producer.submit(load_step) for _ in range(min(steps, prefetch)))
        remaining = steps - len(pending)

        def next_batch():
            nonlocal remaining
            batch = pending.popleft().result()
            if remaining:
                pending.append(producer.submit(load_step))
                remaining -= 1
            return batch

        try:
            yield next_batch
        finally:
            for future in pending:
                future.cancel()
