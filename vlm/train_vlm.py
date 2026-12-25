"""
Pure-JAX Robotics VLM Trainer (Stage 1 Alignment & Stage 2 Multimodal SFT).

Trains our 322M (or 124M/51M) Mini-Llama + SwiGLU Vision Projector + SigLIP ViT
directly on robotics vision annotations (`robotics_vlm_dataset.jsonl`).

Usage:
  # Stage 1 (Projector-only alignment; SigLIP + 322M LLM frozen):
  python -m vlm.train_vlm \\
      --config experiments/vlm_stage1_align.yaml \\
      --data_jsonl /path/to/robotics_vlm_dataset.jsonl \\
      --llm_ckpt ~/ckpts/flagship_320m_fineweb10b.pkl

  # Stage 2 (Robotics SFT; Projector + 322M LLM unfrozen):
  python -m vlm.train_vlm \\
      --config experiments/vlm_stage2_sft.yaml \\
      --data_jsonl /path/to/robotics_vlm_dataset.jsonl \\
      --vlm_ckpt checkpoints/vlm_stage1_align/latest.pkl
"""
import argparse
import json
import os
import pickle
import time
import yaml

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax

from config import GPTConfig, load_experiment_yaml
from model import count_params
from vlm.batches import training_batches
from vlm.siglip import SigLIPConfig, load_siglip_from_hf
from vlm.vlm_data import RoboticsVLMDataset
from vlm.vlm_model import VLMConfig, build_vlm_optimizer, init_vlm_params, vlm_loss_fn


def save_vlm_ckpt(path: str, step: int, params: dict, opt_state, vlm_cfg: VLMConfig):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(
            {
                "step": step,
                "params": jax.device_get(params),
                "opt_state": jax.device_get(opt_state),
                "vlm_cfg": vlm_cfg,
            },
            f,
        )
    os.replace(tmp, path)


def parse_args():
    p = argparse.ArgumentParser(description="Pure-JAX Robotics VLM Trainer")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config (LLM + VLM settings)")
    p.add_argument("--stage", choices=["align", "sft"], default="align")
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--data_jsonl", nargs="+")
    data.add_argument("--llava_dir", help="Directory with images.zip and LLaVA-558K JSON")
    data.add_argument("--sft_dir", help="Prepared multi-ZIP SFT directory from vlm.prepare_sft")
    p.add_argument("--llava_limit", type=int, help="Seeded subset before splitting")
    p.add_argument("--llm_ckpt", type=str, default=None, help="Pretrained LLM checkpoint (.pkl)")
    p.add_argument("--vlm_ckpt", type=str, default=None, help="Stage 1 VLM checkpoint (.pkl) for Stage 2 SFT")
    p.add_argument("--siglip_repo", type=str, default="google/siglip-base-patch16-224")
    p.add_argument("--random_siglip", action="store_true", help="Random tiny SigLIP for fast smoke tests")
    p.add_argument("--unfreeze_vision", action="store_true", help="Also fine-tune SigLIP in Stage 2")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints/vlm_run")

    p.add_argument("--loader_workers", type=int, default=0, help="Parallel image decoder threads")
    p.add_argument("--prefetch", type=int, default=0, help="Optimizer batches to prepare ahead on CPU")

    # Training hyperparams
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--max_text_len", type=int, default=256)
    p.add_argument("--one_epoch", action="store_true",
                   help="Use every LLaVA training pair once with 5%% warmup and fixed evaluation")
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--llm_lr_mult", type=float, default=0.1)
    p.add_argument("--vision_lr_mult", type=float, default=0.05)
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--val_every", type=int, default=100)
    p.add_argument("--fixed_step_sweep", action="store_true",
                   help="Use update-indexed LR, chart by updates and check the image budget")
    p.add_argument("--fixed_eval", action="store_true",
                   help="Reuse validation batches, evaluate after N updates and at the final update")
    p.add_argument("--val_batch_size", type=int, help="Validation batch size (defaults to training batch size)")
    p.add_argument("--val_batches", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--project", type=str, default="jax-robotics-vlm")
    p.add_argument("--wandb_group", default=None)
    p.add_argument("--run_name", type=str, default=None)

    p.add_argument("--benchmark_json", help="Write timing metrics instead of saving checkpoints")
    p.add_argument("--benchmark_skip", type=int, default=3, help="Untimed initial optimizer steps")

    # Small model overrides for smoke tests
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None)
    p.add_argument("--n_layers", type=int, default=None)
    p.add_argument("--d_model", type=int, default=None)
    p.add_argument("--hidden_dim", type=int, default=None)
    p.add_argument("--num_heads", type=int, default=None)
    p.add_argument("--num_kv_heads", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if int(os.environ.get("SLURM_NTASKS", "1")) > 1:
        # When Slurm uses --gpus-per-task=1, each task only sees 1 GPU in CUDA_VISIBLE_DEVICES
        # (index 0), whereas JAX's default Slurm hook expects SLURM_LOCALID as the device index.
        cvd = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
        if len(cvd) == 1:
            jax.distributed.initialize(local_device_ids=[0])
        else:
            jax.distributed.initialize()
    is_main = jax.process_index() == 0
    num_hosts = jax.process_count()
    num_devices = jax.device_count()
    if args.one_epoch:
        if ((not args.llava_dir and not args.sft_dir) or args.llava_limit is not None
                or args.grad_accum != 1 or args.benchmark_json or args.fixed_step_sweep):
            raise ValueError("--one_epoch requires --llava_dir or --sft_dir, grad_accum=1 and no benchmark flags")
        args.fixed_eval = True
    if args.benchmark_json and not 1 <= args.benchmark_skip < args.max_steps:
        raise ValueError("Benchmark requires at least one warmup and one measured step")
    if args.llava_dir and args.stage != "align":
        raise ValueError("LLaVA-Pretrain is only for alignment")
    if args.llava_limit is not None and not args.llava_dir:
        raise ValueError("--llava_limit requires --llava_dir")
    exp = load_experiment_yaml(args.config) if args.config else {}
    model_kwargs = dict(exp.get("model", {}))
    for k in ("dtype", "n_layers", "d_model", "hidden_dim", "num_heads", "num_kv_heads"):
        if getattr(args, k) is not None:
            model_kwargs[k] = getattr(args, k)
    llm_cfg = GPTConfig(**model_kwargs)

    # 1. Load or init SigLIP vision encoder
    if args.random_siglip:
        vis_cfg = SigLIPConfig(
            image_size=64, patch_size=16, hidden_size=128, intermediate_size=256,
            num_heads=4, n_layers=2, dtype=llm_cfg.dtype,
        )
        vis_params = None
    else:
        print(f"Loading pretrained SigLIP from {args.siglip_repo}...", flush=True)
        vis_params, vis_cfg = load_siglip_from_hf(args.siglip_repo, dtype=llm_cfg.dtype)

    if vis_cfg.num_patches + args.max_text_len > llm_cfg.seq_len:
        raise ValueError("Image and text exceed the configured context length")
    vlm_cfg = VLMConfig(llm=llm_cfg, vision=vis_cfg)

    # 2. Load pretrained LLM or Stage 1 VLM weights (replicated across all visible GPUs via SPMD)
    assert args.batch_size % num_devices == 0, (
        f"--batch_size ({args.batch_size}) must be divisible by visible GPUs ({num_devices})"
    )
    local_batch_size = args.batch_size // num_hosts
    mesh = Mesh(np.array(jax.devices()), axis_names=("data",))
    replicated = NamedSharding(mesh, P())
    img_batch_sharding = NamedSharding(mesh, P(None, "data", None, None, None))
    tok_batch_sharding = NamedSharding(mesh, P(None, "data", None))
    eval_img_sharding = NamedSharding(mesh, P("data", None, None, None))
    eval_tok_sharding = NamedSharding(mesh, P("data", None))

    def to_replicated(tree):
        return jax.tree_util.tree_map(
            lambda a: jax.make_array_from_process_local_data(replicated, np.asarray(a, dtype=np.float32)),
            tree,
        )

    key = jax.random.PRNGKey(args.seed)
    if args.vlm_ckpt and os.path.exists(os.path.expanduser(args.vlm_ckpt)):
        ckpt_p = os.path.expanduser(args.vlm_ckpt)
        with open(ckpt_p, "rb") as f:
            ck = pickle.load(f)
        params = to_replicated(ck["params"])
        if is_main:
            print(f"Loaded Stage 1 VLM weights from {ckpt_p}", flush=True)
    else:
        llm_params = None
        if args.llm_ckpt:
            ckpt_p = os.path.expanduser(os.path.expandvars(args.llm_ckpt))
            with open(ckpt_p, "rb") as f:
                ck = pickle.load(f)
            llm_params = jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float32), ck["params"])
            if is_main:
                print(f"Loaded pretrained LLM weights from {ckpt_p}", flush=True)
        params = to_replicated(init_vlm_params(key, vlm_cfg, llm_params=llm_params, vision_params=vis_params))

    n_vis = count_params(params["vision"])
    n_proj = count_params(params["projector"])
    n_llm = count_params(params["llm"])
    if is_main:
        print(
            f"Devices: {num_devices} ({num_hosts} host(s)) | VLM Params | vision: {n_vis:,} | "
            f"projector: {n_proj:,} | llm: {n_llm:,} | total: {n_vis + n_proj + n_llm:,} | "
            f"stage={args.stage} | unfreeze_vision={args.unfreeze_vision}",
            flush=True,
        )

    # 3. Datasets (each host gets a distinct shuffle seed for multi-node data parallelism)
    ds_args = dict(image_size=vis_cfg.image_size, max_text_len=args.max_text_len,
                   seed=args.seed + jax.process_index() * 1000)
    val_batch_size = args.batch_size if args.val_batch_size is None else args.val_batch_size
    if val_batch_size < 1 or val_batch_size % num_devices != 0:
        raise ValueError(f"Validation batch size ({val_batch_size}) must be positive and divisible by {num_devices}")
    local_val_batch = val_batch_size // num_hosts
    source_val_map = {}
    if args.llava_dir:
        from vlm.llava_data import LLaVAAlignment
        train_ds, val_ds = LLaVAAlignment.splits(args.llava_dir, limit=args.llava_limit, **ds_args)
    elif args.sft_dir:
        from vlm.sft_data import PreparedSFTDataset
        train_ds, val_ds = PreparedSFTDataset.splits(args.sft_dir, **ds_args)
        source_val_map = val_ds.source_val_batches(
            local_val_batch,
            max_batches_per_source=max(1, args.val_batches),
        )
        if is_main:
            print(f"Per-source SFT validation enabled: {sorted(source_val_map.keys())}", flush=True)
    else:
        train_ds, val_ds = (RoboticsVLMDataset(args.data_jsonl, stage=args.stage, split=split, **ds_args)
                            for split in ("train", "val"))
    if is_main:
        print(f"Dataset pairs | train: {len(train_ds):,} | val: {len(val_ds):,}", flush=True)

    effective = args.batch_size * args.grad_accum
    if args.one_epoch:
        args.max_steps = (len(train_ds) + effective - 1) // effective
        args.warmup_steps = max(1, round(args.max_steps * 0.05))
        if is_main:
            print(f"One epoch: {len(train_ds)} pairs, {args.max_steps} updates, "
                  f"{args.warmup_steps} warmup updates, peak LR {args.learning_rate}", flush=True)
    if args.fixed_step_sweep:
        if not (args.llava_dir and args.fixed_eval and 0 < args.warmup_steps < args.max_steps):
            raise ValueError("Fixed-step sweep needs LLaVA, fixed evaluation and valid warmup")
        if args.max_steps * effective > len(train_ds):
            raise ValueError("Not enough distinct training records for the requested update budget")
    fixed_batches = None
    if args.fixed_eval:
        if args.val_batches * local_val_batch > len(val_ds):
            raise ValueError("Fixed validation exceeds the held-out split")
        fixed_batches = [val_ds.sample_batch(local_val_batch) for _ in range(args.val_batches)]
        if is_main:
            print(f"Fixed evaluation: {args.val_batches * val_batch_size} examples", flush=True)

    # 4. Stage-aware optimizer & compiled train/eval steps
    freeze_vision = not (args.stage == "sft" and args.unfreeze_vision)
    tx, schedule = build_vlm_optimizer(
        stage=args.stage,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        unfreeze_vision=args.unfreeze_vision,
        vision_lr_mult=args.vision_lr_mult,
        llm_lr_mult=args.llm_lr_mult,
        update_schedule=args.fixed_step_sweep or args.one_epoch,
    )
    opt_state = jax.jit(tx.init, out_shardings=replicated)(params)

    def _train_step(params, opt_state, step, imgs, in_ids, tgt_ids, masks):
        # Accumulate grads across `grad_accum` microbatches via lax.scan
        def micro_fn(carry, batch):
            im, x, y, m = batch
            loss, grads = jax.value_and_grad(vlm_loss_fn)(
                params, im, x, y, m, vlm_cfg, freeze_vision
            )
            acc_loss, acc_grads = carry
            return (acc_loss + loss, jax.tree_util.tree_map(jnp.add, acc_grads, grads)), None

        zero_grads = jax.tree_util.tree_map(jnp.zeros_like, params)
        (sum_loss, sum_grads), _ = jax.lax.scan(
            micro_fn, (jnp.array(0.0, dtype=jnp.float32), zero_grads), (imgs, in_ids, tgt_ids, masks)
        )
        n_acc = imgs.shape[0]
        mean_loss = sum_loss / n_acc
        mean_grads = jax.tree_util.tree_map(lambda g: g / n_acc, sum_grads)
        grad_norm = optax.global_norm(mean_grads)

        updates, new_opt_state = tx.update(mean_grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_opt_state, mean_loss, grad_norm, schedule(step)

    train_step = jax.jit(
        _train_step,
        in_shardings=(
            replicated, replicated, replicated,
            img_batch_sharding, tok_batch_sharding, tok_batch_sharding, tok_batch_sharding,
        ),
        out_shardings=(replicated, replicated, replicated, replicated, replicated),
    )

    eval_step = jax.jit(
        lambda params, im, x, y, m: vlm_loss_fn(params, im, x, y, m, vlm_cfg, True),
        in_shardings=(replicated, eval_img_sharding, eval_tok_sharding, eval_tok_sharding, eval_tok_sharding),
        out_shardings=replicated,
    )

    wandb_run = None
    if is_main and not args.no_wandb:
        import wandb
        wandb_run = wandb.init(
            project=args.project,
            name=args.run_name or f"vlm_{args.stage}",
            group=args.wandb_group,
            config={**vars(args), "effective_batch": effective,
                    "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                    "array_task": os.getenv("SLURM_ARRAY_TASK_ID")},
        )

        axis = "updates" if args.fixed_step_sweep else "images_seen"
        wandb_run.define_metric(axis)
        wandb_run.define_metric("train/*", step_metric=axis)
        wandb_run.define_metric("val/*", step_metric=axis)
        print("W&B run:", wandb_run.url, flush=True)

    # 5. Training loop
    training_start = t0 = time.perf_counter()
    ckpt_path = os.path.join(args.ckpt_dir, "latest.pkl")
    durations, load_times = [], []
    best_val = float("inf")
    last_val = None
    curve = []
    # Use one_epoch=True in training_batches only when single-host (multi-host draws independent slices)
    with training_batches(train_ds, local_batch_size, args.grad_accum, args.max_steps,
                          args.loader_workers, args.prefetch,
                          one_epoch=(args.one_epoch and num_hosts == 1)) as next_batch:
        for step in range(args.max_steps):
            images_seen = (step + 1) * effective
            if args.one_epoch:
                images_seen = min(images_seen, len(train_ds))
            if args.benchmark_json:
                start = time.perf_counter()
            imgs_np, in_np, tgt_np, mask_np = next_batch()
            imgs = jax.make_array_from_process_local_data(img_batch_sharding, imgs_np)
            in_ids = jax.make_array_from_process_local_data(tok_batch_sharding, in_np)
            tgt_ids = jax.make_array_from_process_local_data(tok_batch_sharding, tgt_np)
            masks = jax.make_array_from_process_local_data(tok_batch_sharding, mask_np)

            if args.benchmark_json:
                loaded = time.perf_counter()
            step_arr = jax.make_array_from_process_local_data(replicated, np.array(step, dtype=np.int32))
            params, opt_state, loss, gnorm, lr = train_step(
                params, opt_state, step_arr, imgs, in_ids, tgt_ids, masks
            )

            if args.benchmark_json:
                # Include input I/O, transfers and the entire optimizer update, even with async JAX.
                jax.block_until_ready((params, opt_state, loss, gnorm))
                if step >= args.benchmark_skip:
                    durations.append(time.perf_counter() - start)
                    load_times.append(loaded - start)
                if not np.isfinite([float(loss), float(gnorm)]).all():
                    raise FloatingPointError(f"Nonfinite benchmark step {step}")

            metrics = {}
            if step == 0 or (step + 1) % args.log_every == 0 or step == args.max_steps - 1:
                loss_f, gnorm_f, lr_f = float(loss), float(gnorm), float(lr)
                if not np.isfinite([loss_f, gnorm_f]).all():
                    raise FloatingPointError(f"Nonfinite loss or gradient at step {step}")
                dt = time.perf_counter() - t0
                t0 = time.perf_counter()
                print_log = is_main
                if print_log:
                    print(
                        f"update {step + 1:5d} | loss {loss_f:.4f} | gnorm {gnorm_f:.3f} | lr {lr_f:.2e} | {dt:.2f}s",
                        flush=True,
                    )
                if wandb_run is not None:
                    metrics.update({"train/loss": loss_f, "train/grad_norm": gnorm_f, "train/lr": lr_f})

            evaluate = step > 0 and step % args.val_every == 0
            if args.fixed_eval:
                evaluate = (step + 1) % args.val_every == 0 or step + 1 == args.max_steps
            if evaluate:
                batches = fixed_batches or (val_ds.sample_batch(local_val_batch) for _ in range(args.val_batches))
                vlosses, weights = [], []
                for vim, vx, vy, vm in batches:
                    vlosses.append(float(eval_step(
                        params,
                        jax.make_array_from_process_local_data(eval_img_sharding, vim),
                        jax.make_array_from_process_local_data(eval_tok_sharding, vx),
                        jax.make_array_from_process_local_data(eval_tok_sharding, vy),
                        jax.make_array_from_process_local_data(eval_tok_sharding, vm),
                    )))
                    weights.append(float(vm.sum()) if args.fixed_eval else 1.0)
                vloss = float(np.average(vlosses, weights=weights))
                curve.append(dict(updates=step + 1, images=images_seen,
                                  elapsed_s=time.perf_counter() - training_start, val_loss=vloss))
                if not np.isfinite(vloss):
                    raise FloatingPointError("Nonfinite validation loss")
                if is_main:
                    print(f"--- update {step + 1:5d} | val_loss {vloss:.4f} ---", flush=True)
                if wandb_run is not None:
                    metrics["val/loss"] = vloss
                if source_val_map:
                    src_scores = {}
                    for src_name, s_batches in source_val_map.items():
                        sl, sw = [], []
                        for vim, vx, vy, vm in s_batches:
                            sl.append(float(eval_step(
                                params,
                                jax.make_array_from_process_local_data(eval_img_sharding, vim),
                                jax.make_array_from_process_local_data(eval_tok_sharding, vx),
                                jax.make_array_from_process_local_data(eval_tok_sharding, vy),
                                jax.make_array_from_process_local_data(eval_tok_sharding, vm),
                            )))
                            sw.append(float(vm.sum()) or 1.0)
                        src_scores[src_name] = float(np.average(sl, weights=sw))
                    if is_main:
                        src_str = " | ".join(f"{k} {v:.3f}" for k, v in src_scores.items())
                        print(f"    per-source: {src_str}", flush=True)
                    if wandb_run is not None:
                        for k, v in src_scores.items():
                            metrics[f"val/{k}"] = v
                last_val = vloss
                if is_main and args.one_epoch and vloss < best_val:
                    best_val = vloss
                    best_path = os.path.join(args.ckpt_dir, "best.pkl")
                    save_vlm_ckpt(best_path, step + 1, params, opt_state, vlm_cfg)
                    print(f"New best validation loss {best_val:.5f} -> {best_path}", flush=True)
                    if wandb_run is not None:
                        wandb_run.summary.update({"best_val_loss": best_val, "best_update": step + 1})
                if is_main and not args.benchmark_json and step + 1 < args.max_steps:
                    save_vlm_ckpt(ckpt_path, step + 1, params, opt_state, vlm_cfg)
                t0 = time.perf_counter()

            if is_main and metrics:
                metrics.update(images_seen=images_seen, updates=step + 1,
                               elapsed_s=time.perf_counter() - training_start)
                wandb_run.log(metrics, step=step)

    if is_main and args.benchmark_json:
        device = jax.local_devices()[0]
        stats = device.memory_stats() or {}
        report = dict(fixed_step_sweep=args.fixed_step_sweep, updates=args.max_steps,
                      images_seen=args.max_steps * effective, elapsed_s=time.perf_counter() - training_start,
                      device=device.device_kind, micro=args.batch_size, accum=args.grad_accum,
                      effective=effective, peak_lr=args.learning_rate, steps=args.max_steps, timed_steps=len(durations),
                      images_s=effective * len(durations) / sum(durations),
                      median_ms=float(np.median(durations)) * 1000,
                      workers=args.loader_workers, prefetch=args.prefetch,
                      input_ms=1000 * sum(load_times) / len(load_times),
                      loader_pct=100 * sum(load_times) / sum(durations),
                      peak_bytes=stats.get("peak_bytes_in_use"), limit_bytes=stats.get("bytes_limit"),
                      final_loss=float(loss), val_loss=last_val, curve=curve)
        # Other array tasks can read the shared directory while a trial finishes.
        tmp = f"{args.benchmark_json}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(report, f, allow_nan=False)
        os.replace(tmp, args.benchmark_json)
        if wandb_run is not None:
            wandb_run.summary["images_per_sec"] = report["images_s"]
            if curve:
                wandb_run.summary["best_val_loss"] = min(p["val_loss"] for p in curve)
                wandb_run.summary["final_val_loss"] = last_val
        print("Benchmark", report, flush=True)
    elif is_main:
        save_vlm_ckpt(ckpt_path, args.max_steps, params, opt_state, vlm_cfg)
        if args.one_epoch:
            print(f"Epoch completed: {images_seen} training pairs, best validation loss {best_val:.5f}", flush=True)
            if wandb_run is not None:
                wandb_run.summary["final_val_loss"] = last_val
        print(f"Saved final VLM checkpoint -> {ckpt_path}", flush=True)
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
