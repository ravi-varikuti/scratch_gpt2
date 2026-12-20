"""
Multi-GPU & Multi-Node GPT Pretraining in Pure JAX (modern `jax.sharding` SPMD).

Runs identically on:
  - 1 local GPU (for fast smoke tests)
  - 1 Palmetto node with 2x / 4x V100 (or A100)
  - Multi-node Palmetto Slurm jobs (`srun` + `jax.distributed.initialize()`)

Example (local smoke test):
  python prepare_data.py --dataset local --out_dir data/local
  python train.py --data_dir data/local --dtype float16 --n_layers 4 --d_model 128 \\
      --hidden_dim 512 --num_heads 4 --seq_len 64 --micro_batch_size 8 \\
      --grad_accum_steps 2 --max_steps 100 --val_every 25 --no_wandb
"""
import argparse
import os
import pickle
import time
import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from config import GPTConfig, TrainConfig
from data import ShardedTokenLoader
from model import count_params, init_gpt_params
from optim import build_optimizer, init_loss_scaler, loss_fn, make_train_step


def setup_distributed():
    """Initialize multi-host JAX automatically when launched via Slurm `srun`."""
    ntasks = int(os.environ.get("SLURM_NTASKS", "1"))
    if ntasks > 1:
        jax.distributed.initialize()


def save_checkpoint(path: str, step: int, params, opt_state, scaler):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    ckpt = {
        "step": step,
        "params": jax.device_get(params),
        "opt_state": jax.device_get(opt_state),
        "scaler": jax.device_get(scaler),
    }
    with open(tmp_path, "wb") as f:
        pickle.dump(ckpt, f)
    os.replace(tmp_path, path)  # atomic rename so crashes never corrupt latest.pkl


def load_checkpoint(path: str, replicated_sharding):
    with open(path, "rb") as f:
        ckpt = pickle.load(f)
    params = jax.device_put(ckpt["params"], replicated_sharding)
    opt_state = jax.device_put(ckpt["opt_state"], replicated_sharding)
    scaler = jax.device_put(ckpt["scaler"], replicated_sharding)
    return ckpt["step"], params, opt_state, scaler


def parse_args():
    p = argparse.ArgumentParser(description="Pure-JAX GPT Pretraining")
    # Data & I/O
    p.add_argument("--data_dir", type=str, default="data/local")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--project", type=str, default="jax-gpt-ablations")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--no_wandb", action="store_true")

    # Model (GPTConfig)
    p.add_argument("--vocab_size", type=int, default=50304)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--hidden_dim", type=int, default=2048)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--n_layers", type=int, default=8)
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    p.add_argument("--no_residual_init", action="store_true")
    p.add_argument("--use_remat", action="store_true")
    p.add_argument("--use_rmsnorm", action="store_true")
    p.add_argument("--use_rope", action="store_true")
    p.add_argument("--use_swiglu", action="store_true")
    p.add_argument("--use_qk_norm", action="store_true")

    # Training (TrainConfig)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--micro_batch_size", type=int, default=16, help="Global microbatch across ALL GPUs")
    p.add_argument("--grad_accum_steps", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=10_000)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--learning_rate", type=float, default=3e-4)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--val_every", type=int, default=100)
    p.add_argument("--val_batches", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    setup_distributed()

    is_main = jax.process_index() == 0
    num_devices = jax.device_count()
    num_hosts = jax.process_count()

    assert args.micro_batch_size % num_devices == 0, (
        f"micro_batch_size ({args.micro_batch_size}) must be divisible by total GPUs ({num_devices})"
    )
    local_micro_B = args.micro_batch_size // num_hosts

    model_cfg = GPTConfig(
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        n_layers=args.n_layers,
        dtype=args.dtype,
        use_residual_init=not args.no_residual_init,
        use_remat=args.use_remat,
        use_rmsnorm=args.use_rmsnorm,
        use_rope=args.use_rope,
        use_swiglu=args.use_swiglu,
        use_qk_norm=args.use_qk_norm,
    )
    train_cfg = TrainConfig(
        seed=args.seed,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        learning_rate=args.learning_rate,
        min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay,
        beta1=args.beta1,
        beta2=args.beta2,
        grad_clip=args.grad_clip,
        log_every=args.log_every,
        val_every=args.val_every,
        val_batches=args.val_batches,
    )

    # -----------------------
    # Modern JAX SPMD Sharding (Data Parallelism)
    # -----------------------
    # 1D device mesh across all visible GPUs (single-node or multi-node)
    mesh = Mesh(np.array(jax.devices()), axis_names=("data",))
    replicated = NamedSharding(mesh, P())
    # x_micro shape: (grad_accum_steps, micro_batch_size, seq_len) -> shard axis 1 across GPUs
    batch_sharding = NamedSharding(mesh, P(None, "data", None))
    eval_batch_sharding = NamedSharding(mesh, P("data", None))

    # -----------------------
    # Init model, optimizer, scaler (replicated across GPUs)
    # -----------------------
    key = jax.random.PRNGKey(train_cfg.seed)
    params = jax.device_put(init_gpt_params(key, model_cfg), replicated)
    tx, lr_schedule = build_optimizer(train_cfg)
    opt_state = jax.device_put(tx.init(params), replicated)
    scaler = jax.device_put(init_loss_scaler(model_cfg, train_cfg), replicated)

    ckpt_path = os.path.join(args.ckpt_dir, "latest.pkl")
    start_step = 0
    if args.resume and os.path.exists(ckpt_path):
        start_step, params, opt_state, scaler = load_checkpoint(ckpt_path, replicated)
        if is_main:
            print(f"Resumed from {ckpt_path} at step {start_step}")

    tokens_per_step = train_cfg.micro_batch_size * train_cfg.grad_accum_steps * model_cfg.seq_len
    if is_main:
        print(
            f"Devices: {num_devices} ({num_hosts} host(s)) | "
            f"Params: {count_params(params):,} | "
            f"dtype: {model_cfg.dtype} | "
            f"tokens/step: {tokens_per_step:,}"
        )

    # -----------------------
    # Compiled train & eval steps
    # -----------------------
    train_step = make_train_step(
        tx,
        lr_schedule,
        model_cfg,
        train_cfg,
        in_shardings=(replicated, replicated, replicated, replicated, batch_sharding, batch_sharding),
        out_shardings=(replicated, replicated, replicated, replicated),
    )

    eval_step = jax.jit(
        lambda p, x, y: loss_fn(p, x, y, model_cfg),
        in_shardings=(replicated, eval_batch_sharding, eval_batch_sharding),
        out_shardings=replicated,
    )

    # -----------------------
    # Data loaders
    # -----------------------
    train_loader = ShardedTokenLoader(
        data_dir=args.data_dir,
        split="train",
        seq_len=model_cfg.seq_len,
        local_micro_batch_size=local_micro_B,
        grad_accum_steps=train_cfg.grad_accum_steps,
        seed=train_cfg.seed,
        process_index=jax.process_index(),
        process_count=num_hosts,
    )
    val_loader = ShardedTokenLoader(
        data_dir=args.data_dir,
        split="val",
        seq_len=model_cfg.seq_len,
        local_micro_batch_size=local_micro_B,
        grad_accum_steps=1,
        seed=train_cfg.seed + 999,
        process_index=jax.process_index(),
        process_count=num_hosts,
    )

    # -----------------------
    # W&B (main host only)
    # -----------------------
    wandb_run = None
    if is_main and not args.no_wandb:
        import wandb

        wandb_run = wandb.init(
            project=args.project,
            name=args.run_name,
            config={
                "model": model_cfg.__dict__,
                "train": train_cfg.__dict__,
                "num_devices": num_devices,
                "tokens_per_step": tokens_per_step,
                "param_count": count_params(params),
            },
        )

    # -----------------------
    # Training loop
    # -----------------------
    t0 = time.perf_counter()
    steps_since_log = 0

    for step in range(start_step, train_cfg.max_steps):
        x_local, y_local = train_loader.next_batch()
        x_global = jax.make_array_from_process_local_data(batch_sharding, x_local)
        y_global = jax.make_array_from_process_local_data(batch_sharding, y_local)

        step_arr = jax.device_put(jnp.array(step, dtype=jnp.int32), replicated)
        params, opt_state, scaler, metrics = train_step(
            params, opt_state, scaler, step_arr, x_global, y_global
        )
        steps_since_log += 1

        if step % train_cfg.log_every == 0 or step == train_cfg.max_steps - 1:
            # Block once per log interval to get accurate wall-clock timing
            loss_val = float(metrics["loss"])
            dt = time.perf_counter() - t0
            tok_s = (steps_since_log * tokens_per_step) / max(dt, 1e-6)
            ms_step = (dt / steps_since_log) * 1000.0
            t0 = time.perf_counter()
            steps_since_log = 0

            if is_main:
                print(
                    f"step {step:6d} | loss {loss_val:.4f} | "
                    f"gnorm {float(metrics['grad_norm']):.3f} | "
                    f"lr {float(metrics['lr']):.2e} | "
                    f"scale {float(metrics['loss_scale']):.0f} | "
                    f"{tok_s:,.0f} tok/s ({ms_step:.1f} ms/step)"
                )
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "train/loss": loss_val,
                            "train/grad_norm": float(metrics["grad_norm"]),
                            "train/lr": float(metrics["lr"]),
                            "train/loss_scale": float(metrics["loss_scale"]),
                            "train/skipped": int(metrics["skipped"]),
                            "perf/tokens_per_sec": tok_s,
                            "perf/ms_per_step": ms_step,
                            "tokens_seen": (step + 1) * tokens_per_step,
                        },
                        step=step,
                    )

        if step % train_cfg.val_every == 0 and step > start_step:
            val_losses = []
            for _ in range(train_cfg.val_batches):
                vx, vy = val_loader.sample_random_batch()
                vx_g = jax.make_array_from_process_local_data(eval_batch_sharding, vx[0])
                vy_g = jax.make_array_from_process_local_data(eval_batch_sharding, vy[0])
                val_losses.append(float(eval_step(params, vx_g, vy_g)))
            val_loss = float(np.mean(val_losses))

            if is_main:
                print(f"--- step {step:6d} | val_loss {val_loss:.4f} ---")
                if wandb_run is not None:
                    wandb_run.log({"val/loss": val_loss}, step=step)
                save_checkpoint(ckpt_path, step + 1, params, opt_state, scaler)

    if is_main:
        save_checkpoint(ckpt_path, train_cfg.max_steps, params, opt_state, scaler)
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
