from dataclasses import dataclass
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

    # Suite B: GPT-2 -> Modern LLM architecture ablations (all False = vanilla GPT-2)
    use_rmsnorm: bool = False       # LayerNorm -> RMSNorm
    use_rope: bool = False          # Learned pos_emb -> Rotary Position Embeddings
    use_swiglu: bool = False        # GELU MLP -> SwiGLU gated MLP
    use_qk_norm: bool = False       # RMSNorm on Q and K before attention logits
    rope_theta: float = 10000.0     # RoPE base frequency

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
