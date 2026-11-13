"""Read-only offline inference and log analysis. No optimizer/backward/save-model calls."""
from __future__ import annotations
import collections
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "artifacts"
OUT.mkdir(exist_ok=False)
sys.path.insert(0, str(ROOT))
os.environ.update({"HF_HOME": str(ROOT / ".cache-round1/huggingface"),
    "HF_ENDPOINT": "https://huggingface.co", "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
MANIFEST = ROOT / "round1_results/attempt_20261112_b/run_manifest.json"
runs = json.loads(MANIFEST.read_text())
assert len(runs) == 11 and all(run["status"] == "PASS" for run in runs)
revision = runs[0]["summary"]["model_revision"]
snapshot = ROOT / ".cache-round1/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots" / revision
inputs = [ROOT / "harness_rsi_4060_smoke.py", MANIFEST,
          ROOT / "round1_results/REPORT.md", ROOT / "round1_results/DEPENDENCIES.txt"]
inputs += list(snapshot.glob("*.json")) + list(snapshot.glob("*.safetensors"))
for run in runs:
    folder = ROOT / run["output"]
    inputs += [folder / name for name in ("summary.json", "metadata.json", "metrics.jsonl")]
    inputs += list((folder / "adapter").glob("*"))
    inputs.append(ROOT / run["log"])
inputs = sorted(set(p for p in inputs if p.is_file()))

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def snapshot_inputs():
    return {str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in inputs}

def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

def describe(values):
    vals = sorted(float(value) for value in values)
    def quantile(q):
        pos = (len(vals)-1)*q
        a, b = math.floor(pos), math.ceil(pos)
        return vals[a] + (vals[b]-vals[a])*(pos-a)
    return {"n": len(vals), "mean": statistics.mean(vals),
        "std_population": statistics.pstdev(vals),
        "rms": math.sqrt(statistics.mean(v*v for v in vals)),
        "min": vals[0], "p05": quantile(.05), "median": quantile(.5),
        "p95": quantile(.95), "max": vals[-1],
        "zero_fraction": sum(abs(v) < 1e-12 for v in vals)/len(vals)}

before = snapshot_inputs()
write("inputs_before.json", before)
print("READONLY INPUT SNAPSHOT", len(before), "files", flush=True)
try:
    import torch
    import importlib.metadata
    import harness_rsi_4060_smoke as pilot
    expected_hash = runs[0]["summary"]["source_sha256"]
    assert sha256(ROOT / "harness_rsi_4060_smoke.py") == expected_hash
    assert torch.cuda.is_available()
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    model, tokenizer = pilot.init_model("Qwen/Qwen3-1.7B", 8, revision)
    initial_hash = hashlib.sha256(b"".join(p.detach().float().cpu().numpy().tobytes()
        for p in model.parameters() if p.requires_grad)).hexdigest()
    assert all(p.count_nonzero().item() == 0 for name,p in model.named_parameters() if "lora_B" in name)
    model.eval()
    model.requires_grad_(False)
    ids = pilot.action_ids(tokenizer)
    states = list(itertools.product((0,1), repeat=2))
    policies = []

    def evaluate_policy(label, run=None):
        rows = []
        for state in states:
            targets = pilot.targets(state)
            components = []
            for j in range(2):
                with torch.no_grad():
                    logits_tensor = pilot.choice_logits(model, tokenizer, state, j, ids)
                    p32 = torch.softmax(logits_tensor, dim=-1).cpu().tolist()
                    logits = logits_tensor.cpu().tolist()
                assert all(math.isfinite(x) for x in logits)
                pivot = max(logits)
                exp = [math.exp(v-pivot) for v in logits]
                probs = [v/sum(exp) for v in exp]
                entropy = -sum(p*math.log2(p) for p in probs if p > 0)
                components.append({"component": j, "correct_action": targets[j],
                    "logits": logits, "probabilities": probs,
                    "sampling_softmax_fp32": p32, "correct_probability": probs[targets[j]],
                    "entropy_bits": entropy, "greedy_action": int(logits[1] > logits[0])})
            combinations = []
            for actions in itertools.product((0,1), repeat=2):
                probability = math.prod(components[j]["probabilities"][actions[j]] for j in range(2))
                combinations.append({"actions": actions, "probability": probability,
                    "reward": pilot.reward(state, actions)})
            expected = sum(cell["probability"]*cell["reward"] for cell in combinations)
            q0,q1 = [component["correct_probability"] for component in components]
            closed = .7*(q0+q1)-.7+.25*q0*q1
            assert abs(expected-closed) < 1e-12
            assert abs(sum(cell["probability"] for cell in combinations)-1) < 1e-12
            greedy = pilot.reward(state, tuple(c["greedy_action"] for c in components))
            rows.append({"state": state, "components": components, "combinations": combinations,
                "expected_reward": expected, "greedy_reward": greedy})
        result = {"label": label, "seed": None if run is None else run["seed"],
            "name": "initial" if run is None else run["name"],
            "states": rows, "mean_expected_reward": statistics.mean(r["expected_reward"] for r in rows),
            "mean_greedy_reward": statistics.mean(r["greedy_reward"] for r in rows),
            "mean_correct_probability": [statistics.mean(r["components"][j]["correct_probability"] for r in rows) for j in range(2)],
            "mean_entropy_bits": [statistics.mean(r["components"][j]["entropy_bits"] for r in rows) for j in range(2)]}
        if run:
            result["recorded_final_greedy_reward"] = run["summary"]["final"]["mean_reward"]
            result["greedy_replay_matches"] = abs(result["mean_greedy_reward"]-result["recorded_final_greedy_reward"]) < 1e-10
            result["updates"] = run["steps"]
            result["training_conditions"] = run["summary"]["total_executor_conditions"]
            result["training_update_wall_seconds"] = run["summary"]["update_wall_seconds"]
        write(f"policy_{label}.json", result)
        print("POLICY", label, "expected", result["mean_expected_reward"], "greedy",result["mean_greedy_reward"], flush=True)
        return result

    initial = evaluate_policy("initial")
    policies.append(initial)
    with model.disable_adapter():
        bare_initial = evaluate_policy("initial_disabled_adapter_check")
    baseline_max_diff = max(abs(a["components"][j]["logits"][k]-b["components"][j]["logits"][k])
        for a,b in zip(initial["states"],bare_initial["states"]) for j in range(2) for k in range(2))
    for run in runs:
        label = f"seed{run['seed']}_{run['name']}"
        model.load_adapter(str(ROOT / run["output"] / "adapter"), adapter_name=label,
                           is_trainable=False, torch_device="cuda", autocast_adapter_dtype=True)
        model.set_adapter(label)
        model.eval()
        model.requires_grad_(False)
        assert not any(p.requires_grad for p in model.parameters())
        result = evaluate_policy(label, run)
        result["delta_expected_reward"] = result["mean_expected_reward"]-initial["mean_expected_reward"]
        result["delta_entropy_bits"] = [a-b for a,b in zip(result["mean_entropy_bits"],initial["mean_entropy_bits"])]
        policies.append(result)
    model.set_adapter("default")
    model.eval()
    model.requires_grad_(False)
    final_initial = evaluate_policy("initial_end_stability_check")
    stability = max(abs(a["components"][j]["logits"][k]-b["components"][j]["logits"][k])
        for a,b in zip(initial["states"],final_initial["states"]) for j in range(2) for k in range(2))
    write("inference.json", {"revision": revision, "source_sha256": expected_hash,
        "initial_adapter_hash": initial_hash,
        "initial_adapter_hash_matches_seed42": initial_hash == runs[0]["summary"]["initial_adapter_sha256"],
        "baseline_vs_disabled_max_logit_diff": baseline_max_diff,
        "initial_end_max_logit_diff": stability,
        "probability_definition": "float64 softmax of original restricted 0/1 logits; fp32 sampling probabilities also saved",
        "packages": {name:importlib.metadata.version(name) for name in ["torch","transformers","peft","bitsandbytes","accelerate"]},
        "policies": policies})
    with (OUT / "state_component_probabilities.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["policy","seed","arm","x","y","component","target","p0","p1","p_correct","entropy_bits","state_expected_reward","state_greedy_reward"])
        for p in policies:
            for row in p["states"]:
                for c in row["components"]:
                    writer.writerow([p["label"],p["seed"],p["name"],*row["state"],c["component"],c["correct_action"],*c["probabilities"],c["correct_probability"],c["entropy_bits"],row["expected_reward"],row["greedy_reward"]])

    analyses = []
    for run in runs:
        metrics = [json.loads(line) for line in (ROOT/run["output"]/"metrics.jsonl").read_text().splitlines()]
        all_coefficients = [v for r in metrics for component in r["component_weights"] for v in component]
        active_coefficients = [v for v in all_coefficients if abs(v)>1e-12]
        norms = [r["gradient_norm_before_clip"] for r in metrics]
        original_norms = norms[:]
        clip_scales = [min(1.,1./(v+1e-6)) for v in norms]
        # Validate logged estimator values from the frozen simulator, without drawing actions.
        for r in metrics:
            reconstructed = [pilot.reward(tuple(r["state"]),tuple(a)) for a in r["bundles"]]
            assert all(abs(a-b)<1e-12 for a,b in zip(reconstructed,r["returns"]))
            if run["method"] == "outcome":
                m = statistics.mean(reconstructed)
                sd = math.sqrt(statistics.pvariance(reconstructed))
                expected = [(v-m)/(sd+1e-6) for v in reconstructed]
                assert all(abs(r["component_weights"][j][i]-expected[i])<1e-10 for j in range(2) for i in range(4))
            else:
                for i,a in enumerate(r["bundles"]):
                    selected = [j for j in range(2) if abs(r["component_weights"][j][i])>1e-12]
                    assert len(selected)==1
                    j = selected[0]
                    deleted = list(a); deleted[j] = None
                    expected = 2*(reconstructed[i]-pilot.reward(tuple(r["state"]),tuple(deleted)))
                    assert abs(r["component_weights"][j][i]-expected)<1e-12
        component_stats = []
        for j in range(2):
            values = [v for r in metrics for v in r["component_weights"][j]]
            component_stats.append(describe(values))
        analyses.append({"label":f"seed{run['seed']}_{run['name']}","seed":run["seed"],"name":run["name"],
            "steps":run["steps"],"method":run["method"],
            "all_component_coefficients":describe(all_coefficients),
            "nonzero_coefficients":describe(active_coefficients),
            "component_coefficient_stats":component_stats,
            "coefficient_value_counts":dict(collections.Counter(f"{v:.8f}" for v in all_coefficients)),
            "gradient_norm_preclip":describe(original_norms), "inferred_clip_scale":describe(clip_scales),
            "clip_fraction":sum(v>1 for v in norms)/len(norms),
            "zero_gradient_steps":sum(v==0 for v in norms),
            "zero_return_variance_groups":sum(r["zero_variance_group"] for r in metrics),
            "state_counts":dict(collections.Counter(str(r["state"]) for r in metrics)),
            "coefficient_group_l2":describe([math.sqrt(sum(v*v for c in r["component_weights"] for v in c)) for r in metrics]),
            "training_reward_first4":statistics.mean(r["train_reward"] for r in metrics[:4]),
            "training_reward_last4":statistics.mean(r["train_reward"] for r in metrics[-4:]),
            "missing": ["per-parameter gradient vectors", "actual AdamW parameter-step norms", "historical policy probabilities", "intermediate adapter checkpoints"]})
    write("log_analysis.json", analyses)
    print("LOG ESTIMATOR RECONSTRUCTION PASS", len(analyses), "runs", flush=True)
except BaseException:
    (OUT / "failure_traceback.log").write_text(traceback.format_exc())
    raise
finally:
    after = snapshot_inputs()
    changes = [name for name in before if before[name] != after.get(name)]
    write("readonly_integrity.json", {"input_files":len(before),"unchanged":not changes,
        "changed_inputs":changes,"after":after})
    assert not changes, f"Original input artifacts changed: {changes}"
    print("READONLY INTEGRITY PASS", len(before), "files", flush=True)
