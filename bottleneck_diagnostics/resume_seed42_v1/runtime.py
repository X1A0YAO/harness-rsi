"""Unexecuted CUDA runtime for the reviewed98-update diagnostic contract."""
import os
from bottleneck_diagnostics.contract import ROOT
os.environ.update(HF_HOME=str(ROOT / ".cache-round1/huggingface"), HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                  HF_HUB_DISABLE_TELEMETRY="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                  PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false")
import hashlib
import importlib.metadata
import json
import signal
import sys
import time
import traceback
import torch
import harness_rsi_4060_smoke as original
from bottleneck_diagnostics.contract import ORDER, PLAN, REVISION, new_output, sha
RUN_ID = 'bottleneck_resume_seed42_v1_20261113'
from bottleneck_diagnostics.objectives import STATES, TARGETS, analytic_gradient, objective, summarize


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def append(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def parameter_hash(params):
    return hashlib.sha256(b"".join(p.detach().float().cpu().numpy().tobytes() for p in params)).hexdigest()


def forward_table(model, tokenizer, ids):
    return torch.stack([torch.stack([original.choice_logits(model, tokenizer, state, j, ids)
                                    for j in (0, 1)]) for state in STATES])


def monitor(model, tokenizer, ids, accounting, prompt_tokens):
    was_training = model.training
    model.eval()
    with torch.no_grad():
        probs = forward_table(model, tokenizer, ids).double().softmax(-1).cpu().tolist()
    model.train(was_training)
    accounting["monitor_forward_pairs"] += 8
    accounting["monitor_input_tokens"] += prompt_tokens
    accounting["monitor_reward_enumerations"] += 16
    return summarize(probs)


def run_arm(model, tokenizer, ids, initial, name, method, count, output, total, deadline):
    folder = new_output(output / name)
    params = [p for p in model.parameters() if p.requires_grad]
    with torch.no_grad():
        for p, value in zip(params, initial):
            p.copy_(value.to(p.device))
    start_hash = parameter_hash(params)
    if start_hash != parameter_hash(initial):
        raise AssertionError("Initial adapter restoration failed")
    if not all(p.is_cuda for p in params) or not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("CUDA/4bit requirement failed; CPU fallback forbidden")
    optimizer = torch.optim.AdamW(params, lr=1e-5)
    prompt_lengths = [int(tokenizer.apply_chat_template(
        [{"role": "user", "content": original.prompt(state, j)}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_tensors="pt").shape[-1])
        for state in STATES for j in (0, 1)]
    accounting = {"optimization_forward_pairs": 0, "optimization_input_tokens": 0,
                  "monitor_forward_pairs": 0, "monitor_input_tokens": 0,
                  "monitor_reward_enumerations": 0, "backward_calls": 0,
                  "optimizer_updates": 0, "oracle_information": True,
                  "sampled_training_evaluator_conditions": None}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    initial_values = monitor(model, tokenizer, ids, accounting, sum(prompt_lengths))
    if abs(initial_values["J"] - .07467462021197377) > 1e-5:
        raise AssertionError("Initial restricted policy does not match prior pilots")
    dump(folder / "config.json", {"method": method, "updates": count, "seed": 42,
         "prompt_token_lengths": prompt_lengths, "initial_adapter_hash": start_hash,
         "initial": initial_values, "contract_sha256": sha(PLAN),
         "labels": TARGETS, "joint_backward": True})
    append(folder / "curve.jsonl", {"update": 0, "wall_seconds": time.perf_counter()-started,
                                    **initial_values, "accounting": dict(accounting)})
    first_success = None
    snapshot = initial_values
    for step in range(1, count + 1):
        if time.perf_counter() > deadline:
            raise TimeoutError("Diagnostic wall-time cap reached")
        if total["optimizer_updates"] >= 98:
            raise RuntimeError("Global98-update cap reached")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = forward_table(model, tokenizer, ids)
        accounting["optimization_forward_pairs"] += 8
        accounting["optimization_input_tokens"] += sum(prompt_lengths)
        loss = objective(logits, method)
        g = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        expected = analytic_gradient(logits, method)
        mismatch = float((g - expected).abs().max())
        if mismatch > 5e-7 or not bool(torch.isfinite(loss)):
            raise AssertionError("Live objective/logit-gradient gate failed")
        loss.backward()
        accounting["backward_calls"] += 1
        raw = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        clipped = torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm()
                                                       for p in params if p.grad is not None]))
        if not bool(torch.isfinite(clipped)) or float(clipped) > 1.00001:
            raise AssertionError("Gradient norm gate failed")
        optimizer.step()
        total["optimizer_updates"] += 1
        accounting["optimizer_updates"] += 1
        torch.cuda.synchronize()
        append(folder / "steps.jsonl", {"update": step, "global_updates": total["optimizer_updates"],
               "loss_pre_step": float(loss.detach()), "max_logit_gradient_error": mismatch,
               "raw_gradient_norm": float(raw), "clipped_gradient_norm": float(clipped),
               "wall_seconds": time.perf_counter()-started,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
               "accounting": dict(accounting), "cuda": True})
        if step % 4 == 0 or step == count:
            snapshot = monitor(model, tokenizer, ids, accounting, sum(prompt_lengths))
            if snapshot["positive_control_checkpoint"] and first_success is None:
                first_success = step
            append(folder / "curve.jsonl", {"update": step, "wall_seconds": time.perf_counter()-started,
                                            **snapshot, "accounting": dict(accounting)})
    if accounting["optimizer_updates"] != count or accounting["backward_calls"] != count:
        raise AssertionError("One combined backward/update contract failed")
    if not all(bool(torch.isfinite(p).all()) for p in params):
        raise AssertionError("Nonfinite adapter parameters")
    model.save_pretrained(folder / "adapter")
    result = {"name": name, "method": method, "updates": count, "status": "PASS_IMPLEMENTATION",
              "first_positive_control_checkpoint": first_success,
              "final": snapshot, "accounting": accounting,
              "initial_adapter_hash": start_hash, "final_adapter_hash": parameter_hash(params),
              "wall_seconds_including_save": time.perf_counter()-started,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    dump(folder / "summary.json", result)
    print(name, "IMPLEMENTATION PASS; final J", snapshot["J"], "min_q", snapshot["min_correct_probability"], flush=True)
    return result


def execute(plan, approval_file):
    started = time.perf_counter()
    output = new_output(ROOT / "bottleneck_diagnostics/runs" / RUN_ID)
    total = {"optimizer_updates": 0}
    completed = []
    manifest = {"state": "RUNNING", "completed": completed, "total": total,
                "contract_sha256": sha(PLAN), "approval_record_sha256": sha(approval_file)}
    dump(output / "manifest.json", manifest)
    def interrupted(signum, frame):
        raise InterruptedError("Diagnostic stopped by signal " + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        expected_versions = {"torch": "2.9.1+cu128", "transformers": "4.57.1",
                             "peft": "0.17.1", "accelerate": "1.11.0", "bitsandbytes": "0.48.2"}
        versions = {p: importlib.metadata.version(p) for p in expected_versions}
        if versions != expected_versions:
            raise RuntimeError("Training dependency versions changed")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.manual_seed(42)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        model, tokenizer = original.init_model('/home/lxy/harness-rsi-load-probe-v1/model', 8, None)
        ids = original.action_ids(tokenizer)
        if ids != [15, 16]:
            raise AssertionError("Action token IDs changed")
        initial = [p.detach().cpu().clone() for p in model.parameters() if p.requires_grad]
        dump(output / "environment.json", {"python": sys.version, "packages": versions,
             "gpu": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda,
             "gpu_free_total_bytes": torch.cuda.mem_get_info(), "source_hashes": plan["source_sha256"],
             "nondeterminism": "SDPA backward deterministic warn_only; not bitwise reproducible"})
        for name, method, count in ORDER:
            completed.append(run_arm(model, tokenizer, ids, initial, name, method, count,
                                     output, total, started + 1800))
            dump(output / "manifest.json", manifest)
        if total["optimizer_updates"] != 98:
            raise AssertionError("Final98-update accounting mismatch")
        manifest["state"] = "COMPLETE_DIAGNOSTIC_NOT_ALGORITHM_COMPARISON"
        dump(output / "manifest.json", manifest)
    except BaseException:
        manifest["state"] = "STOPPED_PARTIAL_NO_RETRY"
        dump(output / "manifest.json", manifest)
        (output / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
