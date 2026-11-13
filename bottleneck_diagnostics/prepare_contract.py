"""Prepare a source-frozen review contract; never writes an approval record."""
import json
from pathlib import Path
from .contract import ROOT, PLAN, SOURCES, expected_fields, sha


def main():
    gate = ROOT / "bottleneck_diagnostics/validation_20261113_a/CPU_GATE.json"
    result = json.loads(gate.read_text())
    sources = {p: sha(ROOT/p) for p in SOURCES}
    if result["status"] != "PASS" or result["source_sha256"] != sources:
        raise ValueError("Validation does not match current source")
    plan = {**expected_fields(), "source_sha256": sources,
            "cpu_gate_path": str(gate.relative_to(ROOT)), "cpu_gate_sha256": sha(gate)}
    with PLAN.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(plan, indent=2))
    print("PENDING HUMAN APPROVAL; contract SHA256", sha(PLAN))


if __name__ == "__main__":
    main()
