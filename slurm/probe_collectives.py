"""Verify one global JAX mesh and measure synchronized FP32 collectives."""
import os
import socket
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import multihost_utils as hosts
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def distributed_array(mesh, spec, local):
    return jax.make_array_from_process_local_data(NamedSharding(mesh, spec), local)


def verify(result, expected):
    # Check the full local result once. Propagate failures before the next collective.
    actual = np.asarray(result.addressable_data(0))
    err = float(np.max(np.abs(actual - expected))) if actual.shape == expected.shape else np.inf
    errors = np.asarray(hosts.process_allgather(np.float32(err)))
    if not np.all(np.isfinite(errors) & (errors == 0)):
        raise RuntimeError(f"Per-rank maximum absolute errors: {errors}")


def check_matmul(mesh, rank, world):
    # Column shards of X and matching row shards of W implement Y = sum_i X_i @ W_i.
    def partial(x, w):
        return jax.lax.psum(x @ w, "rank")

    fn = jax.jit(jax.shard_map(partial, mesh=mesh, in_specs=(P(None, "rank"), P("rank", None)),
                               out_specs=P()))
    x = distributed_array(mesh, P(None, "rank"), np.full((64, 32), rank + 1, np.float32))
    w = distributed_array(mesh, P("rank", None), np.full((32, 64), rank + 2, np.float32))
    expected = 32 * sum((i + 1) * (i + 2) for i in range(world))
    verify(fn(x, w), np.full((64, 64), expected, np.float32))
    if rank == 0:
        print(f"PASS sharded matmul {x.shape} @ {w.shape}, summed output = {expected}")


def benchmark(mesh, rank, world, operation, size, repeats):
    # size means the full vector per rank for all-reduce, total gathered output
    # for all-gather, and total local input for reduce-scatter.
    n = size // 4
    chunk = n // world
    width = chunk if operation == "all-gather" else n
    values = np.arange(width, dtype=np.int32) % 31
    local = (values + rank + 1).astype(np.float32)
    spec = P("rank", None)
    x = distributed_array(mesh, spec, local[None, :])

    def collective(block):
        v = block[0]
        if operation == "all-reduce":
            return jax.lax.psum(v, "rank")
        if operation == "all-gather":
            return jax.lax.all_gather(v, "rank", axis=0, tiled=True, to="invarying")
        return jax.lax.psum_scatter(v, "rank", scatter_dimension=0, tiled=True)[None, :]

    out = spec if operation == "reduce-scatter" else P()
    fn = jax.jit(jax.shard_map(collective, mesh=mesh, in_specs=spec, out_specs=out))
    if operation == "all-gather":
        expected = np.concatenate([values + i + 1 for i in range(world)])
    else:
        expected = world * values + world * (world + 1) // 2
        if operation == "reduce-scatter":
            expected = expected.reshape(world, chunk)[rank:rank+1]
    verify(fn(x), expected)
    for _ in range(4):
        fn(x).block_until_ready()
    hosts.sync_global_devices(f"{operation}-{size}")
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(x).block_until_ready()
        durations.append(time.perf_counter() - start)
    # Measure the slowest participant per iteration. Statistics collection is untimed.
    times = np.asarray(hosts.process_allgather(np.array(durations, np.float32))).reshape(world, repeats)
    if rank == 0:
        median, p95 = np.percentile(times.max(axis=0), [50, 95])
        print(f"PASS {operation:15} {size/1024:8.0f} KiB  {median*1e3:9.3f} ms  "
              f"{p95*1e3:9.3f} ms  {size/median/1e9:8.2f} GB/s")


def main():
    rank = int(os.environ["SLURM_PROCID"])
    world = int(os.environ["SLURM_NTASKS"])
    cpu_test = os.environ.get("PROBE_CPU_TEST") == "1"
    if world != 4:
        raise ValueError("Expected exactly four Slurm tasks")
    # Slurm masks each task to one GPU, whose process-local CUDA ordinal is zero.
    jax.distributed.initialize(coordinator_address=os.environ["PROBE_COORDINATOR"],
                               num_processes=world, process_id=rank, local_device_ids=[0],
                               initialization_timeout=120)
    try:
        devices = sorted(jax.devices(), key=lambda d: d.process_index)
        if [d.process_index for d in devices] != list(range(world)):
            raise RuntimeError(f"Expected one device per rank, got {devices}")
        dev = devices[rank]
        print(f"rank={rank} host={socket.gethostname()} CUDA_VISIBLE_DEVICES="
              f"{os.getenv('CUDA_VISIBLE_DEVICES')} device={dev.device_kind}")
        if not cpu_test and dev.platform != "gpu":
            raise RuntimeError("Expected GPU backend")
        mesh = Mesh(np.array(devices), ("rank",))
        check_matmul(mesh, rank, world)
        if rank == 0:
            print("FP32 collective   payload      median         p95      logical bandwidth")
        for size in ([4096, 1048576] if cpu_test else [4096, 1048576, 16777216, 67108864]):
            for op in ("all-reduce", "all-gather", "reduce-scatter"):
                benchmark(mesh, rank, world, op, size, 5 if cpu_test else 30)
        hosts.sync_global_devices("probe-complete")
        if rank == 0:
            print("PASS all distributed checks")
    finally:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main()
