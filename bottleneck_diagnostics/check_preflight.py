"""Post-contract negative admission test; no Torch import in this process."""
import json
import subprocess
import sys
from pathlib import Path
from .contract import ROOT, PLAN, load_plan, sha


def main():
    plan = load_plan()
    out = ROOT / "bottleneck_diagnostics/validation_20261113_a"
    denied = out / "DENIED_APPROVAL_TEST_ONLY.json"
    record = {"approved": False, "contract_sha256": sha(PLAN), "run_id": plan["run_id"],
              "max_total_updates": 98, "human_message_reference": "CPU denial test only; NOT consent"}
    with denied.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    child = '''import json,sys
import harness_rsi_bottleneck_diagnostics as runner
sys.argv=["runner","--approval-file",sys.argv[1]]
try:
    runner.main()
except Exception as e:
    print(json.dumps({"exception":type(e).__name__,"message":str(e),"torch_imported":"torch" in sys.modules,"runtime_imported":"bottleneck_diagnostics.runtime" in sys.modules}))
else:
    raise AssertionError("Explicit denied record was accepted")
'''
    r = json.loads(subprocess.check_output([sys.executable, "-c", child, str(denied)], cwd=ROOT, text=True))
    assert r["exception"] == "PermissionError" and not r["torch_imported"] and not r["runtime_imported"]
    for item in json.loads((out/"CPU_GATE.json").read_text())["historical_inputs"]:
        assert sha(ROOT/item["path"]) == item["sha256"]
    result = {"status": "PASS_POST_CONTRACT_DENIAL", "contract_sha256": sha(PLAN),
              "historical_input_hashes_unchanged": True, "child": r,
              "new_GPU_runs": 0, "new_model_updates": 0}
    with (out/"PREFLIGHT_GATE.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
