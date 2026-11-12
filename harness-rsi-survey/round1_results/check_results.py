"""Post-run evidence audit; reads saved adapters on CPU, no training or model load."""
import hashlib
import json
import math
from pathlib import Path
from safetensors import safe_open

root = Path(__file__).resolve().parent.parent
attempt = root / "round1_results/attempt_20261112_b"
manifest = json.loads((attempt / "run_manifest.json").read_text())
source_hash = hashlib.sha256((root / "harness_rsi_4060_smoke.py").read_bytes()).hexdigest()
def finite(value):
    if isinstance(value, float): assert math.isfinite(value)
    elif isinstance(value, dict):
        for child in value.values(): finite(child)
    elif isinstance(value, list):
        for child in value: finite(child)
checks = []
for run in manifest:
    if run["status"] != "PASS":
        checks.append({"name": run["name"], "seed": run["seed"], "status": run["status"]})
        continue
    output = root / run["output"]
    summary = json.loads((output / "summary.json").read_text())
    metadata = json.loads((output / "metadata.json").read_text())
    metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    finite([summary, metadata, metrics])
    assert summary["source_sha256"] == metadata["source_sha256"] == source_hash
    assert summary["updates"] == len(metrics) == run["steps"]
    assert summary["total_executor_conditions"] == run["steps"] * (8 if run["method"] == "scloo" else 4)
    assert metadata["cuda_used"] and metadata["loaded_in_4bit"]
    nonzero_b = 0
    total_b = 0
    with safe_open(str(output / "adapter/adapter_model.safetensors"), framework="pt", device="cpu") as adapter:
        for key in adapter.keys():
            if ".lora_B." in key:
                tensor = adapter.get_tensor(key)
                assert tensor.isfinite().all().item()
                total_b += 1
                nonzero_b += bool(tensor.count_nonzero().item())
    log = (root / run["log"]).read_text()
    checks.append({"name": run["name"], "seed": run["seed"], "status": "PASS",
        "lora_B_matrices": total_b, "nonzero_lora_B_matrices": nonzero_b,
        "nonzero_gradient_steps": sum(record["gradient_norm_before_clip"] > 0 for record in metrics),
        "sdpa_nondeterminism_warning": "non-deterministic algorithm" in log,
        "checkpoint_no_input_grad_warning": "None of the inputs have requires_grad=True" in log,
        "offline_peft_config_warning": "Could not find a config file" in log})
for seed in (42,43,44):
    runs = [run for run in manifest if run["seed"] == seed and run["status"] == "PASS"]
    if runs:
        assert len({run["summary"]["initial_adapter_sha256"] for run in runs}) == 1
    main = [run for run in runs if not run["name"].endswith("smoke")]
    if len(main) == 3:
        trajectories = [[json.loads(line) for line in (root/run["output"]/"metrics.jsonl").read_text().splitlines()] for run in main]
        assert all(trajectories[0][i]["state"] == trajectories[1][i]["state"] == trajectories[2][i]["state"] for i in range(24))
result = {"source_sha256": source_hash, "run_checks": checks,
    "all_recorded_runs_pass": all(item["status"] == "PASS" for item in checks),
    "total_passed_updates": sum(run["steps"] for run in manifest if run["status"] == "PASS"),
    "total_passed_training_conditions": sum(run["summary"]["total_executor_conditions"] for run in manifest if run["status"] == "PASS")}
(root / "round1_results/CHECKS.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
