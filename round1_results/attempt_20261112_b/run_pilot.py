"""Sequential, gated execution of exactly the task's smoke and pilot arms."""
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ATTEMPT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.update({"HF_HOME": str(ROOT / ".cache-round1" / "huggingface"),
                  "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                  "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TOKENIZERS_PARALLELISM": "false"})
results = []
manifest = ATTEMPT / "run_manifest.json"
if manifest.exists():
    raise RuntimeError("Refusing to overwrite an existing run manifest")

def save():
    manifest.write_text(json.dumps(results, indent=2), encoding="utf-8")

def finite(value):
    if isinstance(value, float):
        assert math.isfinite(value), value
    elif isinstance(value, dict):
        for v in value.values(): finite(v)
    elif isinstance(value, (tuple, list)):
        for v in value: finite(v)

def run(method, steps, seed, name, revision):
    relative = Path("runs") / "round1_20261112_b" / f"seed{seed}" / name
    log = ATTEMPT / f"seed{seed}_{name}.log"
    command = [sys.executable, "-u", "harness_rsi_4060_smoke.py", "--method", method,
               "--steps", str(steps), "--group-size", "4", "--seed", str(seed),
               "--revision", revision, "--output", str(relative)]
    entry = {"method": method, "steps": steps, "seed": seed, "name": name,
             "command": command, "output": str(relative), "log": str(log.relative_to(ROOT)),
             "status": "running", "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    results.append(entry)
    save()
    print("RUN", " ".join(command), flush=True)
    start = time.perf_counter()
    with log.open("x", encoding="utf-8") as stream:
        try:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                     timeout=900, check=False)
            entry["exit_code"] = process.returncode
            assert process.returncode == 0, f"Run failed: see {log}"
            output = ROOT / relative
            summary = json.loads((output / "summary.json").read_text())
            metadata = json.loads((output / "metadata.json").read_text())
            metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
            finite([summary, metadata, metrics])
            assert summary["cuda_used"] and metadata["loaded_in_4bit"]
            assert summary["updates"] == len(metrics) == steps
            assert summary["total_executor_conditions"] == steps * 4 * (2 if method == "scloo" else 1)
            assert summary["peak_allocated_bytes"] > 0
            assert (output / "adapter" / "adapter_model.safetensors").is_file()
            for index, record in enumerate(metrics):
                assert record["cumulative_executor_conditions"] == (index+1) * (8 if method == "scloo" else 4)
                if method == "scloo":
                    for i in range(4):
                        assert sum(record["component_weights"][j][i] != 0 for j in range(2)) == 1
            entry.update(status="PASS", summary=summary)
        except BaseException as error:
            entry.update(status="FAIL", error=repr(error))
            raise
        finally:
            entry["process_wall_seconds"] = time.perf_counter() - start
            save()
    print("PASS", seed, name, summary, flush=True)
    return entry

try:
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    from harness_rsi_4060_smoke import action_ids, prompt
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    revision = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", revision=revision, token=False, local_files_only=True)
    ids = action_ids(tokenizer)
    lengths = []
    for x in (0, 1):
        for y in (0, 1):
            for j in (0, 1):
                lengths.append(len(tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt((x,y), j)}],
                    tokenize=True, add_generation_prompt=True, enable_thinking=False)))
    assert max(lengths) <= 256
    (ATTEMPT / "gate_a.json").write_text(json.dumps({"status": "PASS", "revision": revision,
        "token_ids": ids, "prompt_lengths": lengths,
        "source_sha256": hashlib.sha256((ROOT / "harness_rsi_4060_smoke.py").read_bytes()).hexdigest()}, indent=2))
    print("GATE A PASS", revision, ids, lengths, flush=True)
    # Model retrieval is setup, not GPU training time. Bound it separately.
    download_command = [sys.executable, "-u", "-c",
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download('Qwen/Qwen3-1.7B', revision={revision!r}, token=False, "
        "allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.jinja'], max_workers=4)"]
    download_start = time.perf_counter()
    print("MODEL DOWNLOAD", " ".join(download_command), flush=True)
    subprocess.run(download_command, timeout=1800, check=True)
    snapshot = ROOT / ".cache-round1/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots" / revision
    weight_index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    verified_weights = []
    for name in sorted(set(weight_index["weight_map"].values())):
        weight = snapshot / name
        expected_sha256 = weight.resolve().name
        digest = hashlib.sha256()
        with weight.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        actual_sha256 = digest.hexdigest()
        assert len(expected_sha256) == 64 and actual_sha256 == expected_sha256, f"Weight checksum mismatch: {name}"
        verified_weights.append({"file": name, "bytes": weight.stat().st_size, "sha256": actual_sha256})
    (ATTEMPT / "verified_weights.json").write_text(json.dumps(verified_weights, indent=2))
    print("WEIGHT SHA256 CHECKS PASS", verified_weights, flush=True)
    (ATTEMPT / "model_download.json").write_text(json.dumps({
        "command": download_command, "revision": revision,
        "wall_seconds": time.perf_counter()-download_start, "timeout_seconds": 1800,
        "status": "PASS"}, indent=2))
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    run("outcome", 4, 42, "outcome_smoke", revision)
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    run("scloo", 4, 42, "scloo_smoke", revision)
    print("GATE B PASS; proceeding to pre-authorized Stage C", flush=True)
    for seed in (42, 43, 44):
        current = [run("outcome", 24, seed, "outcome_24", revision),
                   run("scloo", 24, seed, "scloo_24", revision),
                   run("outcome", 48, seed, "outcome_48_budget_matched", revision)]
        hashes = {item["summary"]["initial_adapter_sha256"] for item in current}
        assert len(hashes) == 1, "Starting adapters differ within a seed"
        records = [[json.loads(line) for line in (ROOT / item["output"] / "metrics.jsonl").read_text().splitlines()] for item in current]
        assert all(records[0][i]["state"] == records[1][i]["state"] == records[2][i]["state"] for i in range(24))
        if seed == 42 and sum(item["process_wall_seconds"] for item in current) > 900:
            print("Seed 42 complete; stop additional seeds because runtime exceeds 15 minutes", flush=True)
            break
    print("ROUND 1 COMPLETE", flush=True)
except BaseException:
    import traceback
    (ATTEMPT / "failure_traceback.log").write_text(traceback.format_exc(), encoding="utf-8")
    save()
    raise
