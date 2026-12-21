from typing import NamedTuple
import jax
import jax.numpy as jnp
import optax

from config import GPTConfig, TrainConfig
from model import gpt_forward


# -----------------------
# Weight decay mask
# -----------------------
_NO_DECAY_KEYS = {
    "b1", "b2",
    "gamma1", "beta1", "gamma2", "beta2",
    "final_gamma", "final_beta",
    "q_gamma", "k_gamma",
}

_HIDDEN_MATRIX_KEYS = {"Wq", "Wk", "Wv", "Wo", "W1", "W2", "W_gate", "W_up", "W_down"}


def make_weight_decay_mask(params):
    """
    Returns a boolean pytree matching `params`: True where AdamW weight decay
    should apply (2D weight matrices & embeddings), False for biases and
    LayerNorm/RMSNorm gains/betas.

    NOTE: Why check key names instead of `arr.ndim >= 2`?
    Because `params["blocks"]` was stacked with `jax.vmap`, even 1D biases and
    norm vectors like `b1` have shape `(n_layers, hidden_dim)` -> `ndim == 2`!
    """
    def _should_decay(path, _leaf):
        leaf_key = path[-1].key
        return leaf_key not in _NO_DECAY_KEYS

    return jax.tree_util.tree_map_with_path(_should_decay, params)


def make_mup_param_labels(params):
    """
    Partitions `params` into two groups for `optax.multi_transform` under muP:
      - "hidden": 2D hidden matrices inside transformer blocks -> LR = base_lr / width_mult
      - "base":   embeddings + 1D norms/biases                 -> LR = base_lr
    """
    def _label(path, _leaf):
        leaf_key = path[-1].key
        return "hidden" if leaf_key in _HIDDEN_MATRIX_KEYS else "base"

    return jax.tree_util.tree_map_with_path(_label, params)


# -----------------------
# Optimizer & LR schedule
# -----------------------
def build_optimizer(train_cfg: TrainConfig, model_cfg: GPTConfig | None = None):
    """
    Builds: global-norm grad clipping -> decoupled AdamW with cosine warmup.
    When `model_cfg.use_mup=True`, uses `optax.multi_transform` to scale hidden
    matrix LR by `1 / width_mult` (and hidden WD by `width_mult` to keep effective
    decay `lr * wd` invariant across widths).
    Returns `(tx, lr_schedule)` so we can log the current base LR cleanly.
    """
    decay_steps = max(train_cfg.max_steps, train_cfg.warmup_steps + 1)
    if train_cfg.lr_schedule == "wsd":
        cooldown_steps = max(1, int(round(train_cfg.max_steps * train_cfg.wsd_decay_frac)))
        stable_steps = max(0, train_cfg.max_steps - train_cfg.warmup_steps - cooldown_steps)
        lr_schedule = optax.join_schedules(
            schedules=[
                optax.linear_schedule(0.0, train_cfg.learning_rate, max(train_cfg.warmup_steps, 1)),
                optax.constant_schedule(train_cfg.learning_rate),
                optax.linear_schedule(train_cfg.learning_rate, 0.0, cooldown_steps),
            ],
            boundaries=[train_cfg.warmup_steps, train_cfg.warmup_steps + stable_steps],
        )
    elif train_cfg.lr_schedule == "cosine":
        lr_schedule = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=train_cfg.learning_rate,
            warmup_steps=train_cfg.warmup_steps,
            decay_steps=decay_steps,
            end_value=train_cfg.learning_rate * train_cfg.min_lr_ratio,
        )
    else:
        raise ValueError(f"Unknown lr_schedule: {train_cfg.lr_schedule}")

    if model_cfg is not None and model_cfg.use_mup and model_cfg.mup_width_mult != 1.0:
        m = model_cfg.mup_width_mult
        hidden_lr_schedule = lambda step: lr_schedule(step) / m
        adam_opt = optax.multi_transform(
            transforms={
                "base": optax.adamw(
                    learning_rate=lr_schedule,
                    b1=train_cfg.beta1,
                    b2=train_cfg.beta2,
                    weight_decay=train_cfg.weight_decay,
                    mask=make_weight_decay_mask,
                ),
                "hidden": optax.adamw(
                    learning_rate=hidden_lr_schedule,
                    b1=train_cfg.beta1,
                    b2=train_cfg.beta2,
                    weight_decay=train_cfg.weight_decay * m,
                    mask=make_weight_decay_mask,
                ),
            },
            param_labels=make_mup_param_labels,
        )
    else:
        adam_opt = optax.adamw(
            learning_rate=lr_schedule,
            b1=train_cfg.beta1,
            b2=train_cfg.beta2,
            weight_decay=train_cfg.weight_decay,
            mask=make_weight_decay_mask,
        )

    tx = optax.chain(
        optax.clip_by_global_norm(train_cfg.grad_clip),
        adam_opt,
    )
    return tx, lr_schedule


# -----------------------
# Dynamic FP16 Loss Scaler (for V100)
# -----------------------
class LossScalerState(NamedTuple):
    scale: jax.Array                 # float32 scalar (1.0 when disabled)
    steps_since_overflow: jax.Array  # int32 scalar


def init_loss_scaler(model_cfg: GPTConfig, train_cfg: TrainConfig) -> LossScalerState:
    use_scaling = model_cfg.dtype == "float16"
    init_scale = train_cfg.init_loss_scale if use_scaling else 1.0
    return LossScalerState(
        scale=jnp.array(init_scale, dtype=jnp.float32),
        steps_since_overflow=jnp.array(0, dtype=jnp.int32),
    )


def update_loss_scaler(
    scaler: LossScalerState,
    grads_finite: jax.Array,
    train_cfg: TrainConfig,
) -> LossScalerState:
    """
    Standard dynamic loss scaling rule:
    - On overflow (any inf/nan grad): halve scale (min 1.0), reset counter.
    - On clean step: increment counter; if it hits `loss_scale_window`, double scale.
    """
    next_steps = scaler.steps_since_overflow + 1
    should_grow = next_steps >= train_cfg.loss_scale_window

    grown_scale = jnp.where(should_grow, scaler.scale * 2.0, scaler.scale)
    grown_steps = jnp.where(should_grow, jnp.array(0, dtype=jnp.int32), next_steps)

    new_scale = jnp.where(grads_finite, grown_scale, jnp.maximum(scaler.scale * 0.5, 1.0))
    new_steps = jnp.where(grads_finite, grown_steps, jnp.array(0, dtype=jnp.int32))
    return LossScalerState(scale=new_scale, steps_since_overflow=new_steps)


# -----------------------
# Loss & accumulated train step
# -----------------------
def loss_fn(params, input_ids, target_ids, model_cfg: GPTConfig):
    logits = gpt_forward(params, input_ids, model_cfg)  # (B, T, V) float32
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids)
    return loss.mean()


def make_train_step(
    tx,
    lr_schedule,
    model_cfg: GPTConfig,
    train_cfg: TrainConfig,
    in_shardings=None,
    out_shardings=None,
):
    """
    Returns a jitted `train_step(params, opt_state, scaler, step, x_micro, y_micro)`.

    `x_micro` and `y_micro` have shape `(grad_accum_steps, micro_batch_size, seq_len)`.
    Using `jax.lax.scan` over the accumulation axis avoids unrolling the graph
    and keeps VRAM constant regardless of `grad_accum_steps`.

    When `in_shardings` / `out_shardings` are provided (e.g. `NamedSharding` over a
    1D `("data",)` mesh), XLA automatically runs Data-Parallel SPMD across all GPUs
    and inserts AllReduce for gradients — zero `pmap` boilerplate needed.
    """
    use_scaling = model_cfg.dtype == "float16"

    def train_step(params, opt_state, scaler: LossScalerState, step, x_micro, y_micro):
        scale = scaler.scale if use_scaling else jnp.array(1.0, dtype=jnp.float32)

        def micro_loss_fn(p, x, y):
            loss = loss_fn(p, x, y, model_cfg)
            return loss * scale, loss  # differentiate scaled loss, report unscaled loss

        grad_fn = jax.value_and_grad(micro_loss_fn, has_aux=True)

        def accum_body(carry, batch):
            grad_acc, loss_acc = carry
            x, y = batch
            (_, raw_loss), grads = grad_fn(params, x, y)
            grad_acc = jax.tree_util.tree_map(jnp.add, grad_acc, grads)
            return (grad_acc, loss_acc + raw_loss), None

        init_grads = jax.tree_util.tree_map(jnp.zeros_like, params)
        (grad_sum, loss_sum), _ = jax.lax.scan(
            accum_body,
            (init_grads, jnp.array(0.0, dtype=jnp.float32)),
            (x_micro, y_micro),
        )

        # Average over microbatches and unscale FP16 gradients
        inv_denom = 1.0 / (train_cfg.grad_accum_steps * scale)
        grads = jax.tree_util.tree_map(lambda g: g * inv_denom, grad_sum)
        mean_loss = loss_sum / train_cfg.grad_accum_steps

        # Check finiteness of every gradient leaf (critical for FP16 dynamic scaling)
        grads_finite = jnp.all(
            jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads)])
        )
        grad_norm = optax.global_norm(grads)

        # Compute candidate update, but only apply it if grads are finite
        updates, new_opt_state = tx.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        params = jax.tree_util.tree_map(
            lambda new, old: jnp.where(grads_finite, new, old), new_params, params
        )
        opt_state = jax.tree_util.tree_map(
            lambda new, old: jnp.where(grads_finite, new, old), new_opt_state, opt_state
        )

        new_scaler = update_loss_scaler(scaler, grads_finite, train_cfg) if use_scaling else scaler

        metrics = {
            "loss": mean_loss,
            "grad_norm": grad_norm,
            "lr": lr_schedule(step),
            "loss_scale": new_scaler.scale,
            "skipped": ~grads_finite,
        }
        return params, opt_state, new_scaler, metrics

    if in_shardings is not None or out_shardings is not None:
        return jax.jit(train_step, in_shardings=in_shardings, out_shardings=out_shardings)
    return jax.jit(train_step)


# -----------------------
# Local smoke test
# -----------------------
if __name__ == "__main__":
    from model import init_gpt_params

    for dtype in ("float32", "float16"):
        m_cfg = GPTConfig(
            vocab_size=256,
            seq_len=32,
            d_model=128,
            hidden_dim=512,
            num_heads=4,
            n_layers=4,
            dtype=dtype,
        )
        t_cfg = TrainConfig(
            micro_batch_size=4,
            grad_accum_steps=4,
            max_steps=20,
            warmup_steps=5,
            learning_rate=1e-3,
        )

        key = jax.random.PRNGKey(0)
        params = init_gpt_params(key, m_cfg)

        if dtype == "float32":
            mask = make_weight_decay_mask(params)
            print("Weight decay mask:")
            for path, val in jax.tree_util.tree_leaves_with_path(mask):
                name = "/".join(str(p.key) for p in path)
                print(f"  {name:20s}: {val}")

        tx, lr_sched = build_optimizer(t_cfg)
        opt_state = tx.init(params)
        scaler = init_loss_scaler(m_cfg, t_cfg)
        step_fn = make_train_step(tx, lr_sched, m_cfg, t_cfg)

        # Fixed tiny batch so we can verify loss strictly decreases
        x = jax.random.randint(key, (t_cfg.grad_accum_steps, t_cfg.micro_batch_size, m_cfg.seq_len), 0, m_cfg.vocab_size)
        y = jnp.roll(x, shift=-1, axis=-1)

        losses = []
        for step in range(10):
            params, opt_state, scaler, metrics = step_fn(params, opt_state, scaler, step, x, y)
            losses.append(float(metrics["loss"]))

        print(
            f"[{dtype}] OK | loss: {losses[0]:.4f} -> {losses[-1]:.4f} | "
            f"grad_norm={float(metrics['grad_norm']):.3f} | "
            f"lr={float(metrics['lr']):.2e} | scale={float(metrics['loss_scale']):.0f}"
        )
        assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"
