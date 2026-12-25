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


def token_cycle(rank, local_sequences, seq_len, vocab_size, replay_v100=False):
    """Replay eight sequences per V100 host, or just the first H100 shard."""
    streams = local_sequences // 8 if replay_v100 else 1
    if replay_v100 and local_sequences not in (32, 256):
        raise ValueError("Uneven RNG stream partition")
    rngs = [np.random.default_rng(42 + rank + i) for i in range(streams)]
    for _ in range(4):
        yield np.concatenate([rng.integers(0, vocab_size, (1, local_sequences // streams, seq_len + 1),
                                           dtype=np.int32) for rng in rngs], axis=1)


def training(mesh, rank, world, smoke, *, replay_v100=False, optimized=False):
    # Use the project trainer's actual SPMD gradient reduction, loss scaling and AdamW.
    if smoke:
        cfg = GPTConfig(vocab_size=256, n_layers=1, d_model=32, hidden_dim=64,
                        num_heads=2, seq_len=32, dtype="float16")
        local_batch, warm, steps = 1, 2, 3
    else:
        model = load_experiment_yaml("experiments/curation_124m_base.yaml")["model"]
        model.update(dtype="bfloat16" if optimized else "float16", use_flash_attn=optimized,
                     use_remat=not optimized, seq_len=512)
        cfg = GPTConfig(**model)
        local_batch, warm, steps = (32 if replay_v100 else 4), 5, 30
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
    batches = []
    for tok in token_cycle(rank, local_batch * jax.local_device_count(), cfg.seq_len,
                           cfg.vocab_size, replay_v100):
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
    samples = np.asarray(hosts.process_allgather(np.asarray(times, np.float32))).reshape(jax.process_count(), steps)
    slowest = samples.max(axis=0).astype(float)
    losses = np.array([float(m["loss"]) for m in metrics])
    skipped = sum(int(m["skipped"]) for m in metrics)
    if skipped or not np.isfinite(losses).all():
        raise RuntimeError(f"Invalid FP16 training measurements: skipped={skipped}, losses={losses}")
    tps = tc.micro_batch_size * cfg.seq_len / slowest.mean()
    result = dict(params=int(count_params(params)), seq_len=cfg.seq_len, local_batch=local_batch,
                  dtype=cfg.dtype, warmup=warm, steps=steps, global_batch=tc.micro_batch_size,
                  measured_s=float(slowest.sum()), mean_ms=float(slowest.mean()*1000),
                  tokens_s=float(tps), tokens_s_gpu=float(tps/world),
                  median_ms=float(np.median(slowest)*1000), p95_ms=float(np.percentile(slowest, 95)*1000),
                  last_loss=float(losses[-1]), skipped=skipped)
    if rank == 0:
        print("PASS transformer", result, flush=True)
    return result


def main():
    rank = int(os.environ["SLURM_PROCID"])
    processes = int(os.environ["SLURM_NTASKS"])
    world = 2 * processes
    smoke = os.environ.get("PROBE_CPU_TEST") == "1"
    if world not in (2, 4, 8, 16, 32, 64):
        raise ValueError("Unsupported GPU count")
    out = Path(os.environ["SCALE_DIR"])
    print(f"process={rank}/{processes} host={socket.gethostname()} "
          f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')} "
          f"SLURM_STEP_GPUS={os.getenv('SLURM_STEP_GPUS')}", flush=True)
    # One Slurm task owns both GPUs on a node. The local CUDA namespace is
    # relative to that allocation. Bypass Slurm auto-detection of one GPU per rank.
    if processes > 1:
        jax.distributed.initialize(coordinator_address=os.environ["PROBE_COORDINATOR"],
                                   num_processes=processes, process_id=rank,
                                   local_device_ids=[0, 1], initialization_timeout=240)
    try:
        devices = sorted(jax.devices(), key=lambda d: (d.process_index, d.id))
        if [d.process_index for d in devices] != [i // 2 for i in range(world)]:
            raise RuntimeError(f"Expected two devices per process: {devices}")
        if not smoke and any(d.platform != "gpu" or "V100" not in d.device_kind for d in devices):
            raise RuntimeError(f"Expected V100 GPUs: {devices}")
        print(f"process={rank} local={jax.local_devices()} global_devices={len(devices)}", flush=True)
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
            data = dict(gpus=world, processes=processes, cpu_test=smoke, job=os.getenv("SLURM_JOB_ID"),
                        nodes=os.getenv("SLURM_JOB_NODELIST"), device=devices[0].device_kind,
                        jax=jax.__version__, matmul=matmul, collectives=comms, train=train)
            tmp = out / f"g{world}.tmp"
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
            tmp.replace(out / f"g{world}.json")
            print(f"PASS {world} devices, {processes} processes, results in {out}", flush=True)
    finally:
        if processes > 1:
            jax.distributed.shutdown()


if __name__ == "__main__":
    main()
