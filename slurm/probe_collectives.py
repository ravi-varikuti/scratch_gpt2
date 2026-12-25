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
    err = 0.0
    for shard in result.addressable_shards:
        actual = np.asarray(shard.data)
        target = expected[shard.index]
        if actual.shape != target.shape or not np.isfinite(actual).all():
            err = np.inf
            break
        err = max(err, float(np.max(np.abs(actual - target))))
    errors = np.asarray(hosts.process_allgather(np.float32(err)))
    if not np.all(np.isfinite(errors) & (errors == 0)):
        raise RuntimeError(f"Per-rank maximum absolute errors: {errors}")


def measure(run, name, repeats):
    """Exclude compilation and warmup, then time the slowest rank per iteration."""
    for _ in range(4):
        jax.block_until_ready(run())
    hosts.sync_global_devices(name)
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(run())
        durations.append(time.perf_counter() - start)
    times = np.asarray(hosts.process_allgather(np.array(durations, np.float32))).reshape(jax.process_count(), repeats)
    return times.max(axis=0)


def check_matmul(mesh, rank, world, side=64, inner=None, repeats=0):
    # Column shards of X and matching row shards of W implement Y = sum_i X_i @ W_i.
    inner = inner or 32 * world
    if inner % world:
        raise ValueError("Inner dimension must divide evenly across ranks")
    width = inner // world

    def partial(x, w):
        return jax.lax.psum(x @ w, "rank")

    fn = jax.jit(jax.shard_map(partial, mesh=mesh, in_specs=(P(None, "rank"), P("rank", None)),
                               out_specs=P()))
    local_ranks = [i for i, d in enumerate(mesh.devices.flat) if d.process_index == rank]
    cols = np.concatenate([np.full((side, width), i + 1, np.float32) for i in local_ranks], axis=1)
    rows = np.concatenate([np.full((width, side), i + 2, np.float32) for i in local_ranks])
    x = distributed_array(mesh, P(None, "rank"), cols)
    w = distributed_array(mesh, P("rank", None), rows)
    expected = width * sum((i + 1) * (i + 2) for i in range(world))
    verify(fn(x, w), np.full((side, side), expected, np.float32))
    if rank == 0:
        print(f"PASS sharded matmul {x.shape} @ {w.shape}, summed output = {expected}")
    if repeats:
        times = measure(lambda: fn(x, w), "matmul", repeats)
        return dict(side=side, inner=inner, median_ms=float(np.median(times)*1000),
                    p95_ms=float(np.percentile(times, 95)*1000))


def benchmark(mesh, rank, world, operation, size, repeats):
    # size means the full vector per rank for all-reduce, total gathered output
    # for all-gather, and total local input for reduce-scatter.
    n = size // 4
    chunk = n // world
    width = chunk if operation == "all-gather" else n
    values = np.arange(width, dtype=np.int32) % 31
    local_ranks = [i for i, d in enumerate(mesh.devices.flat) if d.process_index == rank]
    local = np.stack([(values + i + 1).astype(np.float32) for i in local_ranks])
    spec = P("rank", None)
    x = distributed_array(mesh, spec, local)

    def collective(block):
        v = block[0]
        if operation == "all-reduce":
            return jax.lax.psum(v, "rank")
        if operation == "all-gather":
            # One full vector per rank works across JAX versions without the
            # newer "to" keyword or disabling shard_map's replication checks.
            return jax.lax.all_gather(v, "rank", axis=0, tiled=True)[None, :]
        return jax.lax.psum_scatter(v, "rank", scatter_dimension=0, tiled=True)[None, :]

    out = P() if operation == "all-reduce" else spec
    fn = jax.jit(jax.shard_map(collective, mesh=mesh, in_specs=spec, out_specs=out))
    if operation == "all-gather":
        gathered = np.concatenate([values + i + 1 for i in range(world)])
        expected = np.broadcast_to(gathered, (world, n))
    else:
        expected = world * values + world * (world + 1) // 2
        if operation == "reduce-scatter":
            expected = expected.reshape(world, chunk)
    verify(fn(x), expected)
    times = measure(lambda: fn(x), f"{operation}-{size}", repeats)
    median, p95 = np.percentile(times, [50, 95])
    if rank == 0:
        print(f"PASS {operation:15} {size/1024:8.0f} KiB  {median*1e3:9.3f} ms  "
              f"{p95*1e3:9.3f} ms  {size/median/1e9:8.2f} GB/s")
    return dict(operation=operation, bytes=size, median_ms=float(median*1000),
                p95_ms=float(p95*1000), logical_GB_s=float(size/median/1e9))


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
