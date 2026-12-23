"""
Strip optimizer state and loss scaler from a full training checkpoint (`latest.pkl`)
into a compact weights-only checkpoint for permanent backup or VLM initialization.

Example:
  python -m curation.export_weights \\
      --in_ckpt /scratch/$USER/my_llm_ckpts/flagship_320m_10b_8xv100/latest.pkl \\
      --out_ckpt ~/ckpts/flagship_320m_weights_bf16.pkl \\
      --dtype bfloat16
"""
import argparse
import os
import pickle
import jax
import jax.numpy as jnp
import numpy as np


def main():
    p = argparse.ArgumentParser(description="Export compact weights-only checkpoint")
    p.add_argument("--in_ckpt", type=str, required=True)
    p.add_argument("--out_ckpt", type=str, required=True)
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    args = p.parse_args()

    with open(args.in_ckpt, "rb") as f:
        ckpt = pickle.load(f)

    params = ckpt["params"]
    target_dtype = {"float32": np.float32, "bfloat16": jnp.bfloat16, "float16": np.float16}[args.dtype]

    if args.dtype == "bfloat16":
        params_out = jax.tree_util.tree_map(lambda a: np.asarray(jnp.asarray(a, dtype=jnp.bfloat16)), params)
    else:
        params_out = jax.tree_util.tree_map(lambda a: np.asarray(a, dtype=target_dtype), params)

    os.makedirs(os.path.dirname(args.out_ckpt) or ".", exist_ok=True)
    out = {
        "step": ckpt.get("step", 0),
        "params": params_out,
        "dtype": args.dtype,
    }
    with open(args.out_ckpt, "wb") as f:
        pickle.dump(out, f)

    in_mb = os.path.getsize(args.in_ckpt) / 1e6
    out_mb = os.path.getsize(args.out_ckpt) / 1e6
    print(f"Exported {args.in_ckpt} ({in_mb:.1f} MB) -> {args.out_ckpt} ({out_mb:.1f} MB, dtype={args.dtype})")


if __name__ == "__main__":
    main()
