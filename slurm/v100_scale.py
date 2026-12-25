"""One Slurm allocation per V100 count. Run from the repository root as a module."""
import json
import os
from pathlib import Path
import socket
import time

import jax
import numpy as np
from jax.experimental import multihost_utils as hosts
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from config import GPTConfig, TrainConfig, load_experiment_yaml
from model import count_params, init_gpt_params
from optim import build_optimizer, init_loss_scaler, make_train_step
from slurm.probe_collectives import benchmark, check_matmul, distributed_array


def training(mesh, rank, world, smoke):
    # Use the project trainer's actual SPMD gradient reduction, loss scaling and AdamW.
    if smoke:
        cfg = GPTConfig(vocab_size=256, n_layers=1, d_model=32, hidden_dim=64,
                        num_heads=2, seq_len=32, dtype="float16")
        local_batch, warm, steps = 1, 2, 3
    else:
        model = load_experiment_yaml("experiments/curation_124m_base.yaml")["model"]
        model.update(dtype="float16", use_flash_attn=False, use_remat=True, seq_len=512)
        cfg = GPTConfig(**model)
        local_batch, warm, steps = 4, 5, 30
    tc = TrainConfig(micro_batch_size=local_batch * world, grad_accum_steps=1,
                     warmup_steps=warm, max_steps=warm+steps, init_loss_scale=128.0,
                     learning_rate=1e-4)
    replica = NamedSharding(mesh, P())
    shards = NamedSharding(mesh, P(None, "rank", None))
    tx, schedule = build_optimizer(tc, cfg)
    params = jax.device_put(init_gpt_params(jax.random.PRNGKey(0), cfg), replica)
    state = (params, jax.device_put(tx.init(params), replica),
             jax.device_put(init_loss_scaler(cfg, tc), replica))
    fn = make_train_step(tx, schedule, cfg, tc,
                         in_shardings=(replica, replica, replica, replica, shards, shards),
                         out_shardings=(replica, replica, replica, replica))
    # A small cycle of distinct random next-token batches stays on device.
    rng = np.random.default_rng(42 + rank)
    batches = []
    for _ in range(4):
        tok = rng.integers(0, cfg.vocab_size, (1, local_batch, cfg.seq_len + 1), dtype=np.int32)
        batches.append(tuple(distributed_array(mesh, shards.spec, a)
                             for a in (tok[:, :, :-1], tok[:, :, 1:])))
    indices = [jax.device_put(np.int32(i), replica) for i in range(warm + steps)]
    jax.block_until_ready((indices, batches))
    times, metrics = [], []
    for i in range(warm + steps):
        if i == warm:
            hosts.sync_global_devices("training-start")
        start = time.perf_counter()
        p, opt, scaler, m = jax.block_until_ready(fn(*state, indices[i], *batches[i % 4]))
        elapsed = time.perf_counter() - start
        state = (p, opt, scaler)
        if i >= warm:
            times.append(elapsed)
            metrics.append(m)
    samples = np.asarray(hosts.process_allgather(np.asarray(times, np.float32))).reshape(world, steps)
    slowest = samples.max(axis=0).astype(float)
    losses = np.array([float(m["loss"]) for m in metrics])
    skipped = sum(int(m["skipped"]) for m in metrics)
    if skipped or not np.isfinite(losses).all():
        raise RuntimeError(f"Invalid FP16 training measurements: skipped={skipped}, losses={losses}")
    tps = tc.micro_batch_size * cfg.seq_len / slowest.mean()
    result = dict(params=int(count_params(params)), seq_len=cfg.seq_len, local_batch=local_batch,
                  dtype=cfg.dtype, warmup=warm, steps=steps, global_batch=tc.micro_batch_size,
                  tokens_s=float(tps), tokens_s_gpu=float(tps/world),
                  median_ms=float(np.median(slowest)*1000), p95_ms=float(np.percentile(slowest, 95)*1000),
                  last_loss=float(losses[-1]), skipped=skipped)
    if rank == 0:
        print("PASS transformer", result, flush=True)
    return result


def main():
    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    smoke = os.environ.get("PROBE_CPU_TEST") == "1"
    if world not in (2, 4, 8, 16, 32, 64):
        raise ValueError("Unsupported GPU count")
    out = Path(os.environ["SCALE_DIR"])
    jax.distributed.initialize(coordinator_address=os.environ["PROBE_COORDINATOR"],
                               num_processes=world, process_id=rank, local_device_ids=[0],
                               initialization_timeout=240)
    try:
        devices = sorted(jax.devices(), key=lambda d: d.process_index)
        if [d.process_index for d in devices] != list(range(world)):
            raise RuntimeError(f"Expected a single device per rank: {devices}")
        if not smoke and any(d.platform != "gpu" or "V100" not in d.device_kind for d in devices):
            raise RuntimeError(f"Expected V100 GPUs: {devices}")
        print(f"rank {rank}/{world} host={socket.gethostname()} visible={os.getenv('CUDA_VISIBLE_DEVICES')} "
              f"device={devices[rank].device_kind}", flush=True)
        mesh = Mesh(np.array(devices), ("rank",))
        repeats = 3 if smoke else 30
        matmul = check_matmul(mesh, rank, world, side=32 if smoke else 1024,
                              inner=128 if smoke else 4096, repeats=repeats)
        sizes = [4096] if smoke else [4096, 1048576, 16777216, 67108864]
        comms = [benchmark(mesh, rank, world, op, size, repeats) for size in sizes
                 for op in ("all-reduce", "all-gather", "reduce-scatter")]
        train = training(mesh, rank, world, smoke)
        hosts.sync_global_devices("scaling-complete")
        if rank == 0:
            data = dict(gpus=world, cpu_test=smoke, job=os.getenv("SLURM_JOB_ID"),
                        nodes=os.getenv("SLURM_JOB_NODELIST"), device=devices[0].device_kind,
                        jax=jax.__version__, matmul=matmul, collectives=comms, train=train)
            tmp = out / f"g{world}.tmp"
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
            tmp.replace(out / f"g{world}.json")
            print(f"PASS {world} ranks, results in {out}", flush=True)
    finally:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main()
