"""Admission and resource contract. Standard library only; no CUDA initialization."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "bottleneck_diagnostics/RUN_CONTRACT.json"
SOURCES = ("harness_rsi_bottleneck_diagnostics.py", "bottleneck_diagnostics/contract.py",
           "bottleneck_diagnostics/objectives.py", "bottleneck_diagnostics/runtime.py",
           "bottleneck_diagnostics/test_cpu.py", "bottleneck_diagnostics/launch_approved.sh",
           "bottleneck_diagnostics/prepare_contract.py", "bottleneck_diagnostics/validate_cpu.sh",
           "harness_rsi_4060_smoke.py", "paper/BOTTLENECK_DIAGNOSTICS_PREREG.md")
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
RUN_ID = "bottleneck_v1_seed42_20261113"
ORDER = (("CE_gate", "CE", 1), ("CE_main", "CE", 48),
         ("EXACT_J_gate", "EXACT_J", 1), ("EXACT_J_main", "EXACT_J", 48))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_fields():
    return {"version": 1, "run_id": RUN_ID, "seed": 42, "revision": REVISION,
            "model": "Qwen/Qwen3-1.7B", "rank": 8, "alpha": 16,
            "learning_rate": 1e-5, "grad_norm_cap": 1., "max_total_updates": 98,
            "wall_timeout_seconds": 1800, "run_order": [list(x) for x in ORDER],
            "joint_forward_pairs_per_update": 8, "monitor_every_updates": 4,
            "cuda_required": True, "clip_ratio": None, "beta": 0,
            "permission_state": "PENDING_HUMAN_APPROVAL"}


def load_plan(path=PLAN):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    for key, value in expected_fields().items():
        if plan.get(key) != value:
            raise ValueError("Plan mismatch: " + key)
    if plan.get("source_sha256") != {p: sha(ROOT / p) for p in SOURCES}:
        raise ValueError("Source/plan changed since CPU validation")
    gate = ROOT / plan["cpu_gate_path"]
    if sha(gate) != plan["cpu_gate_sha256"]:
        raise ValueError("CPU validation artifact changed")
    gate_data = json.loads(gate.read_text())
    if gate_data["status"] != "PASS" or gate_data["source_sha256"] != plan["source_sha256"]:
        raise ValueError("CPU validation does not match current implementation")
    return plan


def validate_approval(path, plan_path=PLAN):
    plan = load_plan(plan_path)
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    check_approval_record(record, sha(plan_path))
    return plan


def check_approval_record(record, contract_digest):
    if record.get("approved") is not True:
        raise PermissionError("Human approval is not recorded")
    if record.get("contract_sha256") != contract_digest:
        raise PermissionError("Approval does not match this exact contract")
    if record.get("run_id") != RUN_ID or record.get("max_total_updates") != 98:
        raise PermissionError("Approval scope does not match the finite run")
    reference = record.get("human_message_reference")
    if not isinstance(reference, str) or not reference.strip():
        raise PermissionError("Missing human approval reference")


def new_output(path):
    Path(path).mkdir(parents=True, exist_ok=False)
    return Path(path)
