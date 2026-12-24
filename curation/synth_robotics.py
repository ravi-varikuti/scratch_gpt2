"""
Synthetic Robotics & Embodied Reasoning Data Generator (NVIDIA Nemotron + vLLM / API).

Generates high-density robotics reasoning text in two proven pretraining/mid-training formats:
  1. `embodied`  : Structured `<think>...</think>` physical reasoning traces covering
                   3D spatial geometry, grasp stability, collision avoidance, occlusion,
                   bimanual handovers, and failure recovery (aligned with single-arm &
                   bimanual tabletop manipulation).
  2. `textbook`  : Nemotron-CC / Phi-style pedagogical rephrasing of real robotics topics
                   (kinematics, dynamics, force control, SLAM, visual servoing, motion planning)
                   into clear textbook explanations + worked derivations + Q&A.

Supports two backends:
  - `--backend vllm` (default): Offline batched GPU inference via vLLM on cluster A100/L40/H100.
  - `--backend api`           : Any OpenAI-compatible endpoint (e.g. build.nvidia.com via NVIDIA_API_KEY).
  - `--backend dry_run`       : Fast offline smoke-test backend (no GPU/network needed).

Recommended NVIDIA open teacher models for `--model`:
  - `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B`  (fast MoE, native <think>, 1x A100 80GB / L40 48GB)
  - `nvidia/NVIDIA-Nemotron-Nano-9B-v2`      (dense 9B, fits easily on 1x L40 / A100 / V100 32GB)
  - `nvidia/Llama-3.1-Nemotron-Nano-8B-v1`   (dense 8B, strong reasoning, 1x L40 / V100)

Example (on 1x A100 / L40):
  python -m curation.synth_robotics \\
      --mode embodied \\
      --model nvidia/NVIDIA-Nemotron-Nano-9B-v2 \\
      --num_samples 20000 \\
      --out_path /scratch/$USER/my_llm_data/synth/embodied_reasoning.jsonl
"""
import argparse
import json
import os
import random
import time

from curation.filters import QualityFilter


# ---------------------------------------------------------------------------
# Diverse scenario combinatorics for embodied robotics reasoning
# ---------------------------------------------------------------------------
ROBOT_CONFIGS = [
    "a 6-DoF tabletop single-arm robot with a parallel-jaw gripper",
    "a 7-DoF collaborative robot arm with wrist-mounted RGB-D camera and force-torque sensor",
    "a 14-DoF bimanual humanoid upper body with two 7-DoF arms and parallel grippers",
    "a dual-arm tabletop manipulation station with overhead and dual wrist cameras",
]

ENVIRONMENTS = [
    "a cluttered kitchen countertop",
    "a warehouse packing table with cardboard bins",
    "an electronics workbench with small tools and trays",
    "a laboratory bench with beakers, racks, and bottles",
    "a dining table with plates, mugs, utensils, and napkins",
    "a workshop assembly surface with fasteners, brackets, and power tools",
]

OBJECTS = [
    "a ceramic mug filled with hot water",
    "a transparent glass bottle",
    "a folded microfiber cloth",
    "a heavy stainless-steel saucepan",
    "a small M4 hex bolt",
    "a fragile cardboard egg carton",
    "a flexible USB charging cable",
    "a slippery plastic water bottle",
    "a stack of three ceramic plates",
    "a pair of safety scissors",
    "a ripe tomato",
    "a wooden building block",
    "a hinged toolbox lid",
    "a drawstring pouch",
    "a narrow-neck flask",
    "an open Ziploc bag",
]

TASK_PATTERNS = [
    "Pick up {obj1} and place it gently inside or next to {obj2} without colliding with obstacles.",
    "Move {obj1} out of the way to reach {obj2}, which is currently partially occluded behind it.",
    "Perform a coordinated bimanual handover of {obj1} from the left gripper to the right gripper so it can be placed onto {obj2}.",
    "Recover from a failed grasp: the gripper slipped while lifting {obj1} near {obj2}. Diagnose the failure and plan a corrected re-grasp.",
    "Estimate the safest grasp pose, approach vector, and grip force for {obj1} when {obj2} is 4 cm to its left.",
    "Decompose a long-horizon task into ordered atomic skills: clear {obj1}, align {obj2}, and verify task completion.",
    "Reason about physical stability: decide whether {obj1} can be stacked on top of {obj2} and explain the center-of-mass and friction constraints.",
    "Plan a collision-free trajectory around {obj2} while transporting {obj1} upright to avoid spilling or tipping.",
]

TEXTBOOK_TOPICS = [
    "forward and inverse kinematics using Denavit-Hartenberg parameters and product of exponentials",
    "Jacobian matrices, velocity kinematics, and kinematic singularities in 6-DoF and 7-DoF manipulators",
    "force-closure and form-closure grasp analysis with friction cones",
    "impedance control vs admittance control for compliant contact-rich manipulation",
    "collision checking with signed distance fields and RRT* / PRM motion planning",
    "SE(3) rigid body transformations, rotation matrices, quaternions, and Lie algebra twists",
    "hand-eye calibration (AX = XB) for wrist-mounted vs fixed overhead RGB-D cameras",
    "visual servoing (IBVS vs PBVS) and handling camera occlusion during grasping",
    "PID, computed-torque control, and gravity compensation in robot arm dynamics",
    "bimanual manipulation constraints, closed kinematic chains, and coordinated object transport",
    "tactile sensing, slip detection, and adaptive grip force control for deformable objects",
    "trajectory optimization with minimum-jerk splines and joint velocity/acceleration limits",
    "sim-to-real transfer gaps: actuator latency, friction modeling, and domain randomization",
    "task and motion planning (TAMP) combining symbolic preconditions with geometric feasibility",
    "3D point cloud registration, ICP, and 6-DoF object pose estimation from depth images",
]

TEXTBOOK_STYLES = [
    "Write a clear, rigorous textbook section with concrete numerical examples and a short worked problem at the end.",
    "Write an in-depth Q&A dialogue between a robotics graduate student and a professor, working step by step through edge cases and equations.",
    "Write a practical robotics engineering guide explaining the core math, common failure modes on real hardware, and debugging checks.",
]


def build_prompts(mode: str, num_samples: int, seed: int, seed_jsonl: str | None = None) -> list[dict]:
    """Build diverse deterministic prompts for synthetic generation."""
    rng = random.Random(seed)
    prompts = []

    if mode == "textbook" and seed_jsonl and os.path.exists(seed_jsonl):
        # Rephrase real excerpts (e.g. arXiv cs.RO abstracts/sections) into textbook QA
        with open(seed_jsonl, "r", encoding="utf-8") as f:
            raw_docs = [json.loads(line) for line in f if line.strip()]
        for i in range(num_samples):
            doc = raw_docs[i % len(raw_docs)]
            excerpt = doc.get("text", "")[:2500]
            style = rng.choice(TEXTBOOK_STYLES)
            prompt = (
                "You are a robotics professor writing high-clarity educational material for training a "
                "physical-reasoning AI.\n"
                f"{style}\n"
                "Base your explanation on the following robotics research excerpt, expanding the "
                "underlying physics, geometry, and intuition clearly without citing figure numbers "
                "or meta-references to 'the paper':\n\n"
                f"Excerpt:\n{excerpt}\n\nEducational Explanation:"
            )
            prompts.append({"id": f"textbook_seed_{i:07d}", "mode": mode, "prompt": prompt})
        return prompts

    for i in range(num_samples):
        if mode == "embodied":
            robot = rng.choice(ROBOT_CONFIGS)
            env = rng.choice(ENVIRONMENTS)
            obj1, obj2 = rng.sample(OBJECTS, 2)
            task = rng.choice(TASK_PATTERNS).format(obj1=obj1, obj2=obj2)
            # Randomize concrete spatial coordinates so the model learns quantitative 3D reasoning
            x1, y1 = round(rng.uniform(0.25, 0.65), 2), round(rng.uniform(-0.30, 0.30), 2)
            x2, y2 = round(rng.uniform(0.25, 0.65), 2), round(rng.uniform(-0.30, 0.30), 2)
            prompt = (
                "You are an expert embodied robotics planner.\n"
                f"Robot: {robot}.\n"
                f"Workspace: {env} (robot base frame: +X forward, +Y left, +Z up, units in meters).\n"
                f"Scene state: {obj1} is at ({x1}, {y1}, 0.05) m; {obj2} is at ({x2}, {y2}, 0.05) m.\n"
                f"Task: {task}\n\n"
                "First, write a thorough physical and spatial reasoning trace inside <think>...</think> "
                "covering relative coordinates, object properties (mass, fragility, friction, symmetry), "
                "grasp pose, collision hazards, and failure checks. "
                "Then provide a concise, numbered executable skill plan outside the tags."
            )
            prompts.append({"id": f"embodied_{i:07d}", "mode": mode, "prompt": prompt})
        else:
            topic = rng.choice(TEXTBOOK_TOPICS)
            style = rng.choice(TEXTBOOK_STYLES)
            prompt = (
                "You are a robotics and control systems professor.\n"
                f"Topic: {topic}.\n"
                f"{style}\n"
                "Be precise with units, coordinate frames, and physical intuition."
            )
            prompts.append({"id": f"textbook_{i:07d}", "mode": mode, "prompt": prompt})
    return prompts


def generate_vllm(
    prompts: list[dict],
    model_name: str,
    tp_size: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    max_model_len: int,
    gpu_memory_utilization: float,
    chunk_size: int,
):
    """Yield `(item, generated_text)` using offline batched vLLM inference."""
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_name,
        tensor_parallel_size=tp_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
    )
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )

    for start in range(0, len(prompts), chunk_size):
        chunk = prompts[start : start + chunk_size]
        formatted = []
        for item in chunk:
            messages = [{"role": "user", "content": item["prompt"]}]
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                formatted.append(
                    tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
            else:
                formatted.append(item["prompt"])

        outputs = llm.generate(formatted, sampling_params)
        for item, prompt_str, out in zip(chunk, formatted, outputs):
            text = out.outputs[0].text if out.outputs else ""
            # Reasoning models (e.g. Nemotron-3-Nano) often end the chat template with "<think>\n",
            # so the completion only emits "...reasoning...</think>\nanswer". Re-attach "<think>\n".
            if "</think>" in text and "<think>" not in text:
                text = "<think>\n" + text.lstrip()
            elif prompt_str.rstrip().endswith("<think>") and "<think>" not in text:
                text = "<think>\n" + text.lstrip()
            yield item, text


def generate_api(
    prompts: list[dict],
    model_name: str,
    api_base: str,
    api_key_env: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
):
    """Yield `(item, generated_text)` via an OpenAI-compatible API (e.g. NVIDIA Build API)."""
    from openai import OpenAI

    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise EnvironmentError(f"Set environment variable {api_key_env} for --backend api")

    client = OpenAI(base_url=api_base, api_key=api_key)
    for item in prompts:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": item["prompt"]}],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        msg = resp.choices[0].message
        reasoning = getattr(msg, "reasoning_content", None) or ""
        content = msg.content or ""
        if reasoning and "<think>" not in content:
            text = f"<think>\n{reasoning.strip()}\n</think>\n{content.strip()}"
        else:
            text = content
        yield item, text


def generate_dry_run(prompts: list[dict]):
    """Offline deterministic generator for local pipeline smoke tests."""
    for idx, item in enumerate(prompts):
        if item["mode"] == "embodied":
            text = (
                f"<think>\n"
                f"Sample {idx}: Checking workspace coordinates and clearances. "
                f"The target object requires a top-down pre-grasp offset of 0.08 m along +Z to avoid "
                f"lateral collision with neighboring items. Grip force should be capped to avoid slip "
                f"or deformation while keeping center-of-mass directly beneath the wrist axis.\n"
                f"</think>\n"
                f"1. Move end-effector to pre-grasp pose 8 cm above target.\n"
                f"2. Descend vertically at 0.05 m/s and close parallel gripper to 12 N.\n"
                f"3. Lift 10 cm along +Z, translate smoothly to destination, and release."
            )
        else:
            text = (
                f"Robotics Concept Note {idx}: In rigid-body manipulation, the spatial velocity "
                f"of an end-effector is mapped from joint velocities q_dot via the geometric Jacobian "
                f"J(q) such that v = J(q) q_dot. Near singular configurations where det(J J^T) approaches "
                f"zero, small Cartesian motions demand unbounded joint speeds, so damped least-squares "
                f"inverse kinematics is used in practice."
            )
        yield item, text


def load_done_ids(path: str) -> set[str]:
    done = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    continue
    return done


def main():
    p = argparse.ArgumentParser(description="NVIDIA Nemotron Synthetic Robotics Data Generator")
    p.add_argument("--mode", choices=["embodied", "textbook"], default="embodied")
    p.add_argument("--backend", choices=["vllm", "api", "dry_run"], default="vllm")
    p.add_argument("--model", type=str, default="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16")
    p.add_argument("--out_path", type=str, required=True, help="Output JSONL file path")
    p.add_argument("--seed_jsonl", type=str, default=None, help="Optional real robotics excerpts JSONL for textbook mode")
    p.add_argument("--num_samples", type=int, default=10_000, help="Total samples across all shards")
    p.add_argument("--shard_id", type=int, default=0, help="0-indexed worker shard for parallel Slurm arrays")
    p.add_argument("--num_shards", type=int, default=1, help="Total parallel worker shards")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    # vLLM options
    p.add_argument("--tp_size", type=int, default=1, help="Tensor parallel GPU count for vLLM")
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    p.add_argument("--chunk_size", type=int, default=256)
    # API options
    p.add_argument("--api_base", type=str, default="https://integrate.api.nvidia.com/v1")
    p.add_argument("--api_key_env", type=str, default="NVIDIA_API_KEY")
    args = p.parse_args()

    assert 0 <= args.shard_id < args.num_shards, f"Invalid shard_id={args.shard_id} for num_shards={args.num_shards}"
    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
    all_prompts = build_prompts(args.mode, args.num_samples, args.seed, args.seed_jsonl)
    # Disjoint slice for parallel Slurm job arrays: each shard gets 1/num_shards of prompts
    shard_prompts = all_prompts[args.shard_id :: args.num_shards]
    done_ids = load_done_ids(args.out_path)
    pending = [x for x in shard_prompts if x["id"] not in done_ids]
    print(
        f"[{args.mode} shard {args.shard_id}/{args.num_shards}] "
        f"Shard prompts: {len(shard_prompts):,} | Already done: {len(done_ids):,} | Pending: {len(pending):,}",
        flush=True,
    )
    if not pending:
        return

    qfilter = QualityFilter(
        min_chars=200,
        max_chars=12_000,
        require_think_tags=(args.mode == "embodied"),
    )

    t0 = time.perf_counter()
    if args.backend == "vllm":
        stream = generate_vllm(
            pending,
            args.model,
            args.tp_size,
            args.max_tokens,
            args.temperature,
            args.top_p,
            args.max_model_len,
            args.gpu_memory_utilization,
            args.chunk_size,
        )
    elif args.backend == "api":
        stream = generate_api(
            pending,
            args.model,
            args.api_base,
            args.api_key_env,
            args.max_tokens,
            args.temperature,
            args.top_p,
        )
    else:
        stream = generate_dry_run(pending)

    with open(args.out_path, "a", encoding="utf-8") as fout:
        for i, (item, response) in enumerate(stream, 1):
            ok, reason = qfilter.check(response)
            if ok:
                # Format as self-contained pretraining document
                if args.mode == "embodied":
                    doc_text = f"### Robotics Task\n{item['prompt']}\n\n### Reasoning and Plan\n{response.strip()}"
                else:
                    doc_text = response.strip()
                record = {
                    "id": item["id"],
                    "source": f"synth_{args.mode}",
                    "model": args.model,
                    "text": doc_text,
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()

            if i % 100 == 0 or i == len(pending):
                dt = time.perf_counter() - t0
                print(
                    f"Progress {i:,}/{len(pending):,} ({i/max(dt,1e-6):.1f} req/s) | {qfilter.summary()}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
