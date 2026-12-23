"""
Multi-GPU & Multi-Node GPT Pretraining in Pure JAX (modern `jax.sharding` SPMD).

Runs identically on:
  - 1 local GPU (for fast smoke tests)
  - 1 GPU node with 2x / 4x / 8x V100, A100, or H200
  - Multi-node Slurm jobs (`srun` + `jax.distributed.initialize()`)

Example (local smoke test):
  python prepare_data.py --dataset local --out_dir data/local
  python train.py --data_dir data/local --dtype float16 --n_layers 4 --d_model 128 \\
      --hidden_dim 512 --num_heads 4 --seq_len 64 --micro_batch_size 8 \\
      --grad_accum_steps 2 --max_steps 100 --val_every 25 --no_wandb
"""
import argparse
import glob
import os
import pickle
import re
import time
import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from config import GPTConfig, TrainConfig, load_experiment_yaml
from data import ShardedTokenLoader
from model import count_non_emb_params, count_params, init_gpt_params
from optim import build_optimizer, init_loss_scaler, loss_fn, make_train_step


def setup_distributed():
    """Initialize multi-host JAX automatically when launched via Slurm `srun`."""
    ntasks = int(os.environ.get("SLURM_NTASKS", "1"))
    if ntasks > 1:
        jax.distributed.initialize()


def save_checkpoint(
    path: str,
    step: int,
    params,
    opt_state,
    scaler,
    train_loader_state=None,
    val_loader_state=None,
    wandb_run_id=None,
):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    ckpt = {
        "step": step,
        "params": jax.device_get(params),
        "opt_state": jax.device_get(opt_state),
        "scaler": jax.device_get(scaler),
        "train_loader_state": train_loader_state,
        "val_loader_state": val_loader_state,
        "wandb_run_id": wandb_run_id,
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
    return (
        ckpt["step"],
        params,
        opt_state,
        scaler,
        ckpt.get("train_loader_state"),
        ckpt.get("val_loader_state"),
        ckpt.get("wandb_run_id"),
    )


def parse_args():
    p = argparse.ArgumentParser(description="Pure-JAX GPT Pretraining")
    # Experiment YAML config (any CLI flag explicitly passed overrides the YAML)
    p.add_argument("--config", type=str, default=None, help="Path to experiment YAML (e.g. experiments/b5_mini_llama.yaml)")

    # Data & I/O
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--ckpt_dir", type=str, default=None)
    p.add_argument("--init_from", type=str, default=None, help="Load weights only (fresh optimizer) for mid-training / annealing")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--project", type=str, default=None)
    p.add_argument("--group", type=str, default=None)
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--no_wandb", action="store_true")

    # Model (GPTConfig)
    p.add_argument("--vocab_size", type=int, default=None)
    p.add_argument("--seq_len", type=int, default=None)
    p.add_argument("--d_model", type=int, default=None)
    p.add_argument("--hidden_dim", type=int, default=None)
    p.add_argument("--num_heads", type=int, default=None)
    p.add_argument("--num_kv_heads", type=int, default=None)
    p.add_argument("--n_layers", type=int, default=None)
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None)
    p.add_argument("--no_residual_init", action="store_true")
    p.add_argument("--use_remat", action="store_true")
    p.add_argument("--use_flash_attn", action="store_true")
    p.add_argument("--use_rmsnorm", action="store_true")
    p.add_argument("--use_rope", action="store_true")
    p.add_argument("--use_swiglu", action="store_true")
    p.add_argument("--use_qk_norm", action="store_true")
    p.add_argument("--use_mup", action="store_true")
    p.add_argument("--mup_base_width", type=int, default=None)

    # Training (TrainConfig)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--micro_batch_size", type=int, default=None, help="Global microbatch across ALL GPUs")
    p.add_argument("--grad_accum_steps", type=int, default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--warmup_steps", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--min_lr_ratio", type=float, default=None)
    p.add_argument("--lr_schedule", choices=["cosine", "wsd"], default=None)
    p.add_argument("--wsd_decay_frac", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--beta1", type=float, default=None)
    p.add_argument("--beta2", type=float, default=None)
    p.add_argument("--grad_clip", type=float, default=None)
    p.add_argument("--log_every", type=int, default=None)
    p.add_argument("--val_every", type=int, default=None)
    p.add_argument("--val_batches", type=int, default=None)
    return p.parse_args()


def resolve_configs(args):
    """Merge dataclass defaults <- optional YAML config <- explicit CLI overrides."""
    exp = load_experiment_yaml(args.config) if args.config else {}

    model_kwargs = dict(exp.get("model", {}))
    for k in ("vocab_size", "seq_len", "d_model", "hidden_dim", "num_heads", "num_kv_heads", "n_layers", "dtype", "mup_base_width"):
        if getattr(args, k) is not None:
            model_kwargs[k] = getattr(args, k)
    if args.no_residual_init:
        model_kwargs["use_residual_init"] = False
    for flag in ("use_remat", "use_flash_attn", "use_rmsnorm", "use_rope", "use_swiglu", "use_qk_norm", "use_mup"):
        if getattr(args, flag):
            model_kwargs[flag] = True

    train_kwargs = dict(exp.get("train", {}))
    for k in (
        "seed", "micro_batch_size", "grad_accum_steps", "max_steps", "warmup_steps",
        "learning_rate", "min_lr_ratio", "lr_schedule", "wsd_decay_frac",
        "weight_decay", "beta1", "beta2",
        "grad_clip", "log_every", "val_every", "val_batches",
    ):
        if getattr(args, k) is not None:
            train_kwargs[k] = getattr(args, k)

    model_cfg = GPTConfig(**model_kwargs)
    train_cfg = TrainConfig(**train_kwargs)

    run_name = args.run_name or exp.get("run_name")
    project = args.project or exp.get("project", "jax-gpt-ablations")
    group = args.group or exp.get("group")
    data_dir = args.data_dir or exp.get("data_dir", "data/local")
    default_ckpt = os.path.join("checkpoints", run_name or "default")
    ckpt_dir = args.ckpt_dir or exp.get("ckpt_dir", default_ckpt)
    init_from = args.init_from or exp.get("init_from")
    if isinstance(init_from, str):
        init_from = os.path.expanduser(os.path.expandvars(init_from))
    return model_cfg, train_cfg, run_name, project, group, data_dir, ckpt_dir, init_from


def main():
    args = parse_args()
    setup_distributed()

    model_cfg, train_cfg, run_name, project, group, data_dir, ckpt_dir, init_from = resolve_configs(args)

    is_main = jax.process_index() == 0
    num_devices = jax.device_count()
    num_hosts = jax.process_count()

    assert train_cfg.micro_batch_size % num_devices == 0, (
        f"micro_batch_size ({train_cfg.micro_batch_size}) must be divisible by total GPUs ({num_devices})"
    )
    local_micro_B = train_cfg.micro_batch_size // num_hosts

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
    tx, lr_schedule = build_optimizer(train_cfg, model_cfg)
    opt_state = jax.device_put(tx.init(params), replicated)
    scaler = jax.device_put(init_loss_scaler(model_cfg, train_cfg), replicated)

    ckpt_path = os.path.join(ckpt_dir, "latest.pkl")
    start_step = 0
    resumed_train_loader_state = None
    resumed_val_loader_state = None
    resumed_wandb_id = None
    if args.resume and os.path.exists(ckpt_path):
        (
            start_step,
            params,
            opt_state,
            scaler,
            resumed_train_loader_state,
            resumed_val_loader_state,
            resumed_wandb_id,
        ) = load_checkpoint(ckpt_path, replicated)
        if is_main:
            print(f"Resumed from {ckpt_path} at step {start_step} (wandb_id={resumed_wandb_id})")
    elif init_from and os.path.exists(init_from):
        with open(init_from, "rb") as f:
            init_ckpt = pickle.load(f)
        # Always restore master weights in float32 for stable mixed-precision updates
        init_params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float32), init_ckpt["params"])
        params = jax.device_put(init_params, replicated)
        opt_state = jax.device_put(tx.init(params), replicated)
        if is_main:
            print(f"Initialized weights from {init_from} (fresh optimizer, step=0)")

    total_params = count_params(params)
    non_emb_params = count_non_emb_params(params)
    tokens_per_step = train_cfg.micro_batch_size * train_cfg.grad_accum_steps * model_cfg.seq_len
    if is_main:
        print(
            f"Devices: {num_devices} ({num_hosts} host(s)) | "
            f"Params: {total_params:,} (non-emb: {non_emb_params:,}) | "
            f"dtype: {model_cfg.dtype} | muP: {model_cfg.use_mup} (m={model_cfg.mup_width_mult:.2f}) | "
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
        data_dir=data_dir,
        split="train",
        seq_len=model_cfg.seq_len,
        local_micro_batch_size=local_micro_B,
        grad_accum_steps=train_cfg.grad_accum_steps,
        seed=train_cfg.seed,
        process_index=jax.process_index(),
        process_count=num_hosts,
    )
    val_loader = ShardedTokenLoader(
        data_dir=data_dir,
        split="val",
        seq_len=model_cfg.seq_len,
        local_micro_batch_size=local_micro_B,
        grad_accum_steps=1,
        seed=train_cfg.seed + 999,
        process_index=jax.process_index(),
        process_count=num_hosts,
    )
    if resumed_train_loader_state is not None:
        train_loader.load_state_dict(resumed_train_loader_state)
    if resumed_val_loader_state is not None:
        val_loader.load_state_dict(resumed_val_loader_state)

    # Optional multi-domain held-out validation shards: val_<domain>_*.bin
    domain_val_loaders = {}
    for p_path in sorted(glob.glob(os.path.join(data_dir, "val_*_*.bin"))):
        m = re.match(r"^val_([a-zA-Z0-9]+)_\d+\.bin$", os.path.basename(p_path))
        if m:
            domain = m.group(1)
            if domain not in domain_val_loaders:
                domain_val_loaders[domain] = ShardedTokenLoader(
                    data_dir=data_dir,
                    split=f"val_{domain}",
                    seq_len=model_cfg.seq_len,
                    local_micro_batch_size=local_micro_B,
                    grad_accum_steps=1,
                    seed=train_cfg.seed + 1000 + len(domain_val_loaders),
                    process_index=jax.process_index(),
                    process_count=num_hosts,
                )
    if is_main and domain_val_loaders:
        print(f"Multi-domain validation enabled: {sorted(domain_val_loaders.keys())}")

    # -----------------------
    # W&B (main host only; stitches seamlessly on Slurm requeue via id + resume="allow")
    # -----------------------
    wandb_run = None
    if is_main and not args.no_wandb:
        import wandb

        wandb_run = wandb.init(
            project=project,
            group=group,
            name=run_name,
            id=resumed_wandb_id,
            resume="allow",
            config={
                "model": model_cfg.__dict__,
                "train": train_cfg.__dict__,
                "num_devices": num_devices,
                "tokens_per_step": tokens_per_step,
                "param_count": total_params,
                "non_emb_params": non_emb_params,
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
                    tokens_seen = (step + 1) * tokens_per_step
                    wandb_run.log(
                        {
                            "train/loss": loss_val,
                            "train/grad_norm": float(metrics["grad_norm"]),
                            "train/lr": float(metrics["lr"]),
                            "train/loss_scale": float(metrics["loss_scale"]),
                            "train/skipped": int(metrics["skipped"]),
                            "perf/tokens_per_sec": tok_s,
                            "perf/ms_per_step": ms_step,
                            "tokens_seen": tokens_seen,
                            "flops": 6.0 * non_emb_params * tokens_seen,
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

            domain_losses = {}
            for dom, d_loader in domain_val_loaders.items():
                d_vals = []
                for _ in range(train_cfg.val_batches):
                    vx, vy = d_loader.sample_random_batch()
                    vx_g = jax.make_array_from_process_local_data(eval_batch_sharding, vx[0])
                    vy_g = jax.make_array_from_process_local_data(eval_batch_sharding, vy[0])
                    d_vals.append(float(eval_step(params, vx_g, vy_g)))
                domain_losses[dom] = float(np.mean(d_vals))

            if is_main:
                dom_str = "".join(f" | {d} {v:.4f}" for d, v in domain_losses.items())
                print(f"--- step {step:6d} | val_loss {val_loss:.4f}{dom_str} ---")
                if wandb_run is not None:
                    tokens_seen = (step + 1) * tokens_per_step
                    log_dict = {
                        "val/loss": val_loss,
                        "tokens_seen": tokens_seen,
                        "flops": 6.0 * non_emb_params * tokens_seen,
                    }
                    for d, v in domain_losses.items():
                        log_dict[f"val/{d}"] = v
                    wandb_run.log(log_dict, step=step)
                save_checkpoint(
                    ckpt_path,
                    step + 1,
                    params,
                    opt_state,
                    scaler,
                    train_loader_state=train_loader.state_dict(),
                    val_loader_state=val_loader.state_dict(),
                    wandb_run_id=wandb_run.id if wandb_run is not None else resumed_wandb_id,
                )
            # Exclude eval/checkpoint time from training tok/s measurement
            t0 = time.perf_counter()
            steps_since_log = 0

    if is_main:
        save_checkpoint(
            ckpt_path,
            train_cfg.max_steps,
            params,
            opt_state,
            scaler,
            train_loader_state=train_loader.state_dict(),
            val_loader_state=val_loader.state_dict(),
            wandb_run_id=wandb_run.id if wandb_run is not None else resumed_wandb_id,
        )
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
