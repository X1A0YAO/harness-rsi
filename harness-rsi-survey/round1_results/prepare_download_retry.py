"""One recorded download-only repair; never changes training code or budgets."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent.parent
a = root / "round1_results/attempt_20261112_a"
b = root / "round1_results/attempt_20261112_b"
b.mkdir(exist_ok=False)
revision = json.loads((a / "gate_a.json").read_text())["revision"]
source = (a / "run_pilot.py").read_text()
source = source.replace("round1_20261112_a", "round1_20261112_b")
source = source.replace('revision = HfApi(token=False).model_info("Qwen/Qwen3-1.7B").sha', f"revision = {revision!r}")
source = source.replace('revision=revision, token=False)\n    ids', 'revision=revision, token=False, local_files_only=True)\n    ids')
source = source.replace("timeout=1200", "timeout=1800").replace('"timeout_seconds": 1200', '"timeout_seconds": 1800')
verification = '''    snapshot = ROOT / ".cache-round1/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots" / revision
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
'''
source = source.replace('    (ATTEMPT / "model_download.json").write_text', verification + '    (ATTEMPT / "model_download.json").write_text')
(b / "run_pilot.py").write_text(source)
launcher = (a / "launch.sh").read_text().replace("attempt_20261112_a", "attempt_20261112_b")
launcher = launcher.replace("export HF_ENDPOINT=", "export HF_HUB_DISABLE_XET=1\nexport HF_ENDPOINT=")
(b / "launch.sh").write_text(launcher)
(b / "REPAIR.json").write_text(json.dumps({
    "reason": "Original fixed-revision model download hit 1200-second timeout, before GPU runs",
    "model_revision": revision, "repair": "HF_HUB_DISABLE_XET=1; HTTP resume; verify SHA256 of every weight shard",
    "download_timeout_seconds": 1800, "maximum_download_repairs": 1,
    "training_changes": False, "gpu_training_previously_started": False,
    "expected_gpu_arms": "2 four-update smoke runs then 3 prescribed arms for seeds 42,43,44 if gates pass"
}, indent=2))
print("Prepared one bounded model-download repair:", b)
