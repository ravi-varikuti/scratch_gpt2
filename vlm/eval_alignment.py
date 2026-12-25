"""Evaluate a trusted full-epoch alignment checkpoint without training or weight downloads."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from html import escape
import json
import math
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import optax
from PIL import Image

from vlm.llava_data import LLaVAAlignment
from vlm.vlm_model import vlm_forward


def held_out_indices(val, selection_count):
    """Replay the trainer's first validation draws, excluding every caption of those images."""
    if not 0 <= selection_count < len(val):
        raise ValueError("Invalid checkpoint-selection size for the validation split")
    order = list(val._indices(len(val)))
    seen = {val.pairs[i][0] for i in order[:selection_count]}
    result = []
    for i in order[selection_count:]:
        name = val.pairs[i][0]
        if name not in seen:
            result.append(int(i))
            seen.add(name)
    if len(result) < 2:
        raise ValueError("Need at least two unseen images to construct mismatched pairs")
    return result


def make_functions(cfg, vocab_size):
    @jax.jit
    def score(params, images, x, y, mask):
        logits = vlm_forward(params, images, x, cfg)
        nll = optax.softmax_cross_entropy_with_integer_labels(logits, y)
        return (nll * mask).sum(axis=1)

    @jax.jit
    def predict(params, images, ids, positions):
        logits = vlm_forward(params, images, ids, cfg)
        # Exclude unused padding rows of the model vocabulary.
        return logits[jnp.arange(len(ids)), positions, :vocab_size].argmax(-1)

    return score, predict


def generate(predict, params, dataset, images, prompts, max_new_tokens):
    """Greedy captioning from prompt tokens only. No reference tokens enter the model."""
    ids = np.full((len(prompts), dataset.max_text_len), dataset.eot, dtype=np.int32)
    starts = []
    for row, prompt in enumerate(prompts):
        p = dataset.enc.encode_ordinary(prompt)
        ids[row, :len(p)] = p
        starts.append(len(p))
    pos = np.array(starts, dtype=np.int32)
    done = np.zeros(len(prompts), dtype=bool)
    images = jnp.asarray(images)
    for _ in range(max_new_tokens):
        active = (~done) & (pos < ids.shape[1])
        if not active.any():
            break
        token = np.asarray(predict(params, images, ids, pos - 1))
        done |= token == dataset.eot
        write = active & ~done
        ids[write, pos[write]] = token[write]
        pos[write] += 1
    return [dataset.enc.decode(ids[i, start:pos[i]].tolist()) for i, start in enumerate(starts)]


def summarize(rows):
    tokens = sum(r["tokens"] for r in rows)
    result = {"images": len(rows), "caption_tokens": tokens}
    for key in ("matched", "shuffled", "gray"):
        nll = sum(r[key] for r in rows) / tokens
        if not math.isfinite(nll):
            raise ValueError(f"Nonfinite {key} loss")
        result[key + "_loss"] = nll
        result[key + "_ppl"] = math.exp(nll)
    for key in ("shuffled", "gray"):
        result[key + "_gap"] = result[key + "_loss"] - result["matched_loss"]
    result["matched_win_pct"] = 100 * np.mean([
        1.0 if r["matched"] < r["shuffled"] else 0.5 if r["matched"] == r["shuffled"] else 0.0
        for r in rows])
    return result


def gallery(path, samples, archive):
    # Embed the original JPEGs locally. Only scalar results go to W&B.
    with path.open("w", encoding="utf-8") as f:
        f.write("""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Alignment caption review</title>
<style>body{max-width:920px;margin:auto;padding:20px;font:16px/1.5 system-ui}
article{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:24px;
padding:22px 0;border-top:1px solid #999}img{width:100%;max-height:400px;object-fit:contain}
p{white-space:pre-wrap;overflow-wrap:anywhere;margin:0 0 12px}</style>
<h1>Alignment caption review</h1><p>Greedy decoding from the image and prompt alone.</p>""")
        for sample in samples:
            name = sample["image"]
            data = base64.b64encode(archive.read(name)).decode("ascii")
            mime = Image.MIME.get(Image.registered_extensions().get(Path(name).suffix.lower()), "image/jpeg")
            f.write(f'<article><img loading="lazy" alt="{escape(name)}" src="data:{mime};base64,{data}"><div>')
            for key in ("prompt", "generated", "reference"):
                value = sample[key] or "(empty)"
                f.write(f'<b>{key.title()}</b><p>{escape(value)}</p>')
            f.write("</div></article>")


def evaluate(args, params, cfg, val):
    order = held_out_indices(val, args.selection_count)
    if args.limit:
        order = order[:args.limit]
    if len(order) < 2:
        raise ValueError("Evaluation needs two or more images")
    score, predict = make_functions(cfg, val.enc.n_vocab)
    rows, samples = [], []
    print(f"Scoring {len(order)} held-out images", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            pairs = [val.pairs[i] for i in indices]
            images, x, y, mask = (np.stack(part) for part in zip(*pool.map(val._sample, indices)))
            # Rotate across the entire random permutation, including a singleton final batch.
            next_name = val.pairs[order[(start + len(indices)) % len(order)]][0]
            wrong = np.roll(images, -1, axis=0)
            wrong[-1] = val._load_image(next_name)
            text = tuple(map(jnp.asarray, (x, y, mask)))
            losses = {k: np.asarray(score(params, im, *text)) for k, im in
                      (("matched", images), ("shuffled", wrong), ("gray", np.zeros_like(images)))}
            for j, (name, _, _) in enumerate(pairs):
                rows.append(dict(image=name, shuffled_image=val.pairs[order[(start+j+1) % len(order)]][0],
                                 tokens=int(mask[j].sum()), **{k: float(v[j]) for k, v in losses.items()}))
            count = min(len(indices), args.captions - len(samples))
            if count > 0:
                generated = generate(predict, params, val, images[:count],
                                     [p[1] for p in pairs[:count]], args.max_new_tokens)
                for (name, prompt, ref), caption in zip(pairs[:count], generated):
                    samples.append(dict(image=name, prompt=prompt, generated=caption, reference=ref))
                    print(f"{name} | Generated: {caption!r} | Reference: {ref!r}", flush=True)
            if len(rows) % (args.batch_size * 25) == 0:
                print(f"Scored {len(rows)}/{len(order)}", flush=True)
    result = summarize(rows)
    for filename, records in (("scores.jsonl", rows), ("captions.jsonl", samples)):
        with (args.out / filename).open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    gallery(args.out / "captions.html", samples, val.archive)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--llava_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0, help="Must match training split seed")
    parser.add_argument("--selection_count", type=int, default=384)
    parser.add_argument("--max_text_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=48)
    parser.add_argument("--captions", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.captions < 0 or args.max_new_tokens < 1 or args.limit < 0:
        parser.error("Invalid batch, generation or sample count")
    args.out.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("rb") as f:
        ck = pickle.load(f)
    cfg, step = ck["vlm_cfg"], ck["step"]
    params = jax.device_put(ck["params"])
    del ck
    if cfg.vision.num_patches + args.max_text_len > cfg.llm.seq_len:
        parser.error("Evaluation exceeds the checkpoint context window")
    print(f"Checkpoint {args.checkpoint}, update {step}, device {jax.devices()[0]}", flush=True)
    train, val = LLaVAAlignment.splits(args.llava_dir, cfg.vision.image_size, args.max_text_len, args.seed)
    del train
    with val.archive:
        metrics = evaluate(args, params, cfg, val)
    metrics["checkpoint_update"] = step
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out / "metrics.json").write_text(json.dumps({"config": config, "metrics": metrics},
                                                      indent=2, allow_nan=False))
    print(json.dumps(metrics, indent=2), flush=True)
    if args.wandb:
        import wandb
        with wandb.init(project="jax-robotics-vlm", group="llava-pre-sft-eval",
                        name=f"{args.checkpoint.parent.name}-{args.checkpoint.stem}",
                        job_type="evaluation", config=config) as run:
            run.log(metrics)


if __name__ == "__main__":
    main()
