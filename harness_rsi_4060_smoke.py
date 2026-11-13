#!/usr/bin/env python3
"""8GB-friendly Harness-RSI policy-gradient smoke test.

This is a *synthetic*, two-component contextual-bandit environment. It trains
one Qwen3 proposer with QLoRA; it does NOT run a real API executor, create code
patches, implement full GRPO/PPO clipping, or establish an ACL result.

Modes:
    --self-test       Check the exact component-LOO gradient identity on CPU.
    --method outcome  Group-normalized, outcome-only REINFORCE (GRPO-style).
    --method scloo    Sparse component-LOO REINFORCE, one deletion per bundle.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import hashlib
import importlib.metadata
import platform
import sys
import time
from pathlib import Path


def targets(state: tuple[int, int]) -> tuple[int, int]:
    x, y = state
    return x ^ y, 1 - y


def reward(state: tuple[int, int], edits: tuple[int | None, int | None]) -> float:
    """A deletion is None, *not* the valid edit with value zero."""
    desired = targets(state)
    result = sum(
        (0.35 if edit == target else -0.35)
        for edit, target in zip(edits, desired)
        if edit is not None
    )
    if all(edit is not None and edit == target for edit, target in zip(edits, desired)):
        result += 0.25  # interaction makes LOO different from singleton effect
    return float(result)


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _bernoulli_score(action: int, p: float) -> float:
    """d/dlogit log pi(action)."""
    return action - p


def self_test() -> None:
    """Exact, non-Monte-Carlo check of sparse LOO unbiasedness.

    For fixed context and independent Bernoulli edits, enumerate four bundles
    and both uniformly selected deletion indices. Check that expected REINFORCE
    gradient equals an analytic finite-difference of expected reward.
    """
    state = (1, 1)
    logits = [0.27, -0.46]
    probs = [_sigmoid(v) for v in logits]

    def expected_return(z: list[float]) -> float:
        ps = [_sigmoid(v) for v in z]
        return sum(
            math.prod(ps[j] if a[j] else 1 - ps[j] for j in range(2))
            * reward(state, a)
            for a in itertools.product((0, 1), repeat=2)
        )

    expected_gradient = [0.0, 0.0]
    for a in itertools.product((0, 1), repeat=2):
        prob_a = math.prod(probs[j] if a[j] else 1 - probs[j] for j in range(2))
        base_reward = reward(state, a)
        for j in range(2):
            removed = list(a)
            removed[j] = None
            delta = base_reward - reward(state, tuple(removed))
            # For uniform J: P(J=j) * 1/P(J=j) == 1.
            expected_gradient[j] += prob_a * _bernoulli_score(a[j], probs[j]) * delta

    eps = 1e-5
    for j in range(2):
        up, down = logits.copy(), logits.copy()
        up[j] += eps
        down[j] -= eps
        numeric = (expected_return(up) - expected_return(down)) / (2 * eps)
        assert math.isclose(expected_gradient[j], numeric, rel_tol=1e-6, abs_tol=1e-7), (
            j, expected_gradient[j], numeric
        )
    print("PASS: exact sparse-LOO policy gradient == finite-difference objective gradient")


def prompt(state: tuple[int, int], component: int) -> str:
    x, y = state
    if component == 0:
        rule = "For the PROMPT component, the desired setting equals x XOR y."
        name = "PROMPT"
    else:
        rule = "For the RECOVERY component, the desired setting equals 1 minus y."
        name = "RECOVERY"
    return (
        "You are proposing ONE independent harness configuration change. "
        "Two valid settings are 0 and 1.\n"
        f"Current failure summary: x={x}, y={y}.\n{rule}\n"
        f"Return exactly one digit, 0 or 1, for component {name}."
    )


def init_model(model_id: str, rank: int, revision: str | None = None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if not torch.cuda.is_available():
        raise RuntimeError("Training needs an NVIDIA CUDA GPU. Use --self-test for CPU checks.")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, token=False)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        token=False,
        quantization_config=quantization,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.0,  # preserve rollout/scoring policy equality
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.train()
    model.print_trainable_parameters()
    return model, tokenizer


def action_ids(tokenizer) -> list[int]:
    ids = []
    for digit in ("0", "1"):
        tokens = tokenizer.encode(digit, add_special_tokens=False)
        if len(tokens) != 1:
            raise RuntimeError(f"'{digit}' did not tokenize to exactly one token: {tokens}")
        ids.append(tokens[0])
    if ids[0] == ids[1]:
        raise RuntimeError("The two action tokens must differ")
    return ids


def choice_logits(model, tokenizer, state, component, ids):
    import torch

    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt(state, component)}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    ).to("cuda")
    if inputs.shape[1] > 256:
        raise RuntimeError(f"Prompt has {inputs.shape[1]} tokens; reduce to 256")
    result = model(input_ids=inputs)
    # This pilot uses a *restricted two-token action space*. In a real harness,
    # the sampled action should be an entire typed patch with its token logprob.
    return result.logits[0, -1, ids].float()


def evaluate(model, tokenizer, ids, count: int = 64) -> dict:
    import torch

    was_training = model.training
    model.eval()
    scores = []
    with torch.no_grad():
        for index in range(count):
            state = ((index // 2) % 2, index % 2)
            edits = tuple(
                int(torch.argmax(choice_logits(model, tokenizer, state, j, ids)).item())
                for j in range(2)
            )
            scores.append(reward(state, edits))
    if was_training:
        model.train()
    return {"mean_reward": sum(scores) / len(scores), "num_tasks": count}


def train(args):
    import torch

    result_dir = Path(args.output)
    result_dir.mkdir(parents=True, exist_ok=False)
    wall_start = time.perf_counter()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    # Keep the task-state sequence identical across baseline and S-CLOO.
    state_rng = random.Random(args.seed)
    credit_rng = random.Random(args.seed + 1_000_003)
    model, tokenizer = init_model(args.model, args.lora_rank, args.revision)
    ids = action_ids(tokenizer)
    # Only LoRA adapter weights require gradients.
    trainable = [p for p in model.parameters() if p.requires_grad]
    initial_adapter_hash = hashlib.sha256(b"".join(
        p.detach().float().cpu().numpy().tobytes() for p in trainable
    )).hexdigest()
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    records = []
    metadata = {
        "args": vars(args), "model_revision": getattr(model.config, "_commit_hash", None),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": sys.version, "platform": platform.platform(),
        "packages": {n: importlib.metadata.version(n) for n in
                     ["torch", "transformers", "peft", "accelerate", "bitsandbytes"]},
        "cuda_runtime": torch.version.cuda, "cuda_used": True,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "gpu_free_total_bytes_at_start": torch.cuda.mem_get_info(),
        "action_token_ids": ids, "initial_adapter_sha256": initial_adapter_hash,
        "trainable_parameters": sum(p.numel() for p in trainable),
        "loaded_in_4bit": bool(getattr(model, "is_loaded_in_4bit", False)),
        "deterministic_algorithms": "warn_only; CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "evaluation_scope": "8 repetitions of 4 ID contexts; greedy smoke checks, not OOD",
    }
    (result_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    before = evaluate(model, tokenizer, ids, count=8)
    print("initial eval:", before, flush=True)

    torch.cuda.synchronize()
    training_start = time.perf_counter()
    cumulative_conditions = 0
    for step in range(args.steps):
        step_start = time.perf_counter()
        state = (state_rng.randrange(2), state_rng.randrange(2))
        # Factorization: each component is sampled separately, conditioned on
        # the shared state, NEVER on the other component's sampled edit.
        with torch.no_grad():
            samples = []
            for component in range(2):
                logits = choice_logits(model, tokenizer, state, component, ids)
                probs = torch.softmax(logits, dim=-1)
                samples.append(
                    torch.multinomial(probs, args.group_size, replacement=True).tolist()
                )
        bundles = [(samples[0][i], samples[1][i]) for i in range(args.group_size)]
        returns = [reward(state, b) for b in bundles]

        if args.method == "outcome":
            # One-update GRPO-style score-function baseline; not the full PPO
            # clipped, multi-iteration implementation of TRL's GRPOTrainer.
            mean = sum(returns) / len(returns)
            variance = sum((v - mean) ** 2 for v in returns) / len(returns)
            stdev = math.sqrt(variance)
            weights = [[(v - mean) / (stdev + 1e-6) for v in returns] for _ in range(2)]
            deletion_evals = 0
        else:
            weights = [[0.0] * args.group_size for _ in range(2)]
            deletion_evals = 0
            for i, bundle in enumerate(bundles):
                j = credit_rng.randrange(2)
                removed = list(bundle)
                removed[j] = None
                # P(J=j)=1/2, so use inverse-propensity 2.
                weights[j][i] = 2.0 * (returns[i] - reward(state, tuple(removed)))
                deletion_evals += 1

        optimizer.zero_grad(set_to_none=True)
        losses = []
        for component in range(2):
            logits = choice_logits(model, tokenizer, state, component, ids)
            log_probs = torch.log_softmax(logits, dim=-1)
            sampled_indices = torch.tensor(samples[component], device="cuda", dtype=torch.long)
            advantages = torch.tensor(weights[component], device="cuda", dtype=torch.float32)
            loss = -(log_probs[sampled_indices] * advantages).sum() / args.group_size
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step + 1}")
            losses.append(float(loss.detach()))
            loss.backward()  # free graph before scoring the other component
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        cumulative_conditions += args.group_size + deletion_evals
        record = {
            "step": step + 1,
            "train_reward": sum(returns) / len(returns),
            "executor_conditions": args.group_size + deletion_evals,
            "method": args.method,
            "state": state, "bundles": bundles, "returns": returns,
            "component_weights": weights,
            "cumulative_executor_conditions": cumulative_conditions,
            "zero_variance_group": len(set(returns)) == 1,
            "loss": sum(losses), "gradient_norm_before_clip": float(grad_norm),
            "update_wall_seconds": time.perf_counter() - step_start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        if (step + 1) % args.eval_every == 0 or step == 0:
            record.update({f"heldout_{k}": v for k, v in evaluate(model, tokenizer, ids, 8).items()})
        print(json.dumps(record), flush=True)
        records.append(record)
        with (result_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")

    torch.cuda.synchronize()
    training_wall_seconds = time.perf_counter() - training_start
    if not all(torch.isfinite(p).all().item() for p in trainable):
        raise RuntimeError("Nonfinite adapter parameters after training")
    after = evaluate(model, tokenizer, ids, count=8)
    print("final eval:", after, flush=True)
    model.save_pretrained(result_dir / "adapter")
    tokenizer.save_pretrained(result_dir / "adapter")
    summary = {
        "model": args.model,
        "method": args.method,
        "seed": args.seed,
        "initial": before,
        "final": after,
        "total_executor_conditions": sum(r["executor_conditions"] for r in records),
        "updates": len(records), "training_wall_seconds_including_monitoring": training_wall_seconds,
        "update_wall_seconds": sum(r["update_wall_seconds"] for r in records),
        "wall_seconds_including_load_eval_save": time.perf_counter() - wall_start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "zero_variance_groups": sum(r["zero_variance_group"] for r in records),
        "cuda_used": True, "initial_adapter_sha256": initial_adapter_hash,
        "model_revision": metadata["model_revision"], "source_sha256": metadata["source_sha256"],
    }
    (result_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--method", choices=("outcome", "scloo"), default="scloo")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="runs/scloo-smoke")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.group_size < 2:
            parser.error("--group-size must be >= 2")
        if args.steps <= 0 or args.eval_every <= 0:
            parser.error("--steps and --eval-every must be positive")
        train(args)


if __name__ == "__main__":
    main()
