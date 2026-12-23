from dataclasses import dataclass, fields
import os
import yaml
import jax.numpy as jnp


@dataclass(frozen=True)
class GPTConfig:
    """
    Model configuration.

    `frozen=True` makes this dataclass immutable and hashable, which is required
    when passing `cfg` as a static argument to `jax.jit(..., static_argnums=...)`.
    """
    # 50257 (GPT-2) padded to a multiple of 64 for V100/A100 Tensor Core efficiency
    vocab_size: int = 50304
    seq_len: int = 512
    d_model: int = 512
    hidden_dim: int = 2048
    num_heads: int = 8
    n_layers: int = 8

    # Precision for activations / matmuls (master weights always stay float32):
    # - "float32"  : debugging / baseline
    # - "float16"  : V100 Tensor Cores (pair with dynamic loss scaling)
    # - "bfloat16" : A100 Tensor Cores (no loss scaling needed)
    dtype: str = "float32"

    # Ablation & memory flags
    use_residual_init: bool = True  # Scale Wo & W2/W_down init by 1 / sqrt(2 * n_layers)
    use_remat: bool = False         # Gradient checkpointing per transformer block
    use_flash_attn: bool = False    # cuDNN FlashAttention (A100/H100/H200 BF16/FP16 only)

    # Suite B: GPT-2 -> Modern LLM architecture ablations (all False = vanilla GPT-2)
    use_rmsnorm: bool = False       # LayerNorm -> RMSNorm
    use_rope: bool = False          # Learned pos_emb -> Rotary Position Embeddings
    use_swiglu: bool = False        # GELU MLP -> SwiGLU gated MLP
    use_qk_norm: bool = False       # RMSNorm on Q and K before attention logits
    rope_theta: float = 10000.0     # RoPE base frequency
    num_kv_heads: int | None = None # None = MHA (num_heads); < num_heads = GQA/MQA

    # Round 2: Maximal Update Parameterization (muP, Yang et al. 2022)
    # Enables zero-shot LR transfer as d_model scales from mup_base_width upward.
    use_mup: bool = False
    mup_base_width: int = 256

    @property
    def kv_heads(self) -> int:
        return self.num_heads if self.num_kv_heads is None else self.num_kv_heads

    @property
    def mup_width_mult(self) -> float:
        return (self.d_model / self.mup_base_width) if self.use_mup else 1.0

    @property
    def compute_dtype(self) -> jnp.dtype:
        return {
            "float32": jnp.float32,
            "float16": jnp.float16,
            "bfloat16": jnp.bfloat16,
        }[self.dtype]


@dataclass(frozen=True)
class TrainConfig:
    """
    Optimization & training loop configuration.
    """
    seed: int = 0

    # Global batch (sequences) = micro_batch_size * grad_accum_steps
    # (In Milestone 3, micro_batch_size is sharded across all GPUs via DP.)
    micro_batch_size: int = 16
    grad_accum_steps: int = 4

    # Optimization (standard LLM AdamW defaults; great ablation targets)
    max_steps: int = 10_000
    warmup_steps: int = 200
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1       # Cosine decays to min_lr_ratio * learning_rate
    lr_schedule: str = "cosine"     # "cosine" or "wsd" (Warmup-Stable-Decay)
    wsd_decay_frac: float = 0.2     # Fraction of max_steps in WSD cooldown (peak -> 0)
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Dynamic loss scaling (only active when model_cfg.dtype == "float16")
    init_loss_scale: float = 65536.0  # 2**16
    loss_scale_window: int = 2000     # Double scale after N clean steps

    # Logging / eval
    log_every: int = 10
    val_every: int = 100
    val_batches: int = 10


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _validate_fields(section: dict, cls, section_name: str):
    valid = {f.name for f in fields(cls)}
    unknown = set(section.keys()) - valid
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section_name}': {sorted(unknown)}")


def load_experiment_yaml(path: str) -> dict:
    """
    Loads an experiment YAML file, resolving optional `base: <other.yaml>`
    inheritance relative to the file's directory, and validates all `model` /
    `train` keys against `GPTConfig` and `TrainConfig` so typos fail loudly.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base_name = cfg.pop("base", None)
    if base_name is not None:
        base_path = os.path.join(os.path.dirname(path), base_name)
        cfg = _deep_merge(load_experiment_yaml(base_path), cfg)

    _validate_fields(cfg.get("model", {}), GPTConfig, "model")
    _validate_fields(cfg.get("train", {}), TrainConfig, "train")

    # Expand $USER / ~ in paths
    for key in ("data_dir", "ckpt_dir", "init_from"):
        if key in cfg and isinstance(cfg[key], str):
            cfg[key] = os.path.expanduser(os.path.expandvars(cfg[key]))

    return cfg
