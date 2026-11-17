"""CPU-only audit. Does not load a model or make network requests."""
import json
import importlib.util
from pathlib import Path

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
spec = importlib.util.spec_from_file_location("original_contracts", ROOT / "bottleneck_diagnostics/output_semantics_contract_v1/contracts.py")
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)
plan = json.loads((B / "PLAN.json").read_text(encoding="utf-8"))
gold = {t["id"]: t["gold"] for t in plan["tasks"]}
rows = []
for path in sorted(B.glob("*_result.json")):
    row = json.loads(path.read_text(encoding="utf-8"))
    result = row["result"]
    item = {"task_id": row["task_id"], "harness": row["harness"], "stage": row["stage"],
            "status": result["status"], "error": result.get("error"), "source": path.name}
    if result["status"] == "completed" and row["stage"] == "review":
        packet = contract.answer_value(result["answer"], role="EXECUTOR_VALUE")
        metric = contract._metric.score(packet["rendered"] if packet["accepted"] else "", contract._metric.parse_number(gold[row["task_id"]]))
        item.update(strict=packet["accepted"], correct=bool(metric["numeric_correct"]), interface=packet)
    rows.append(item)
finals = [r for r in rows if r["stage"] == "review" and r["status"] == "completed"]
result = {"attempts": len(rows), "completed_calls": sum(r["status"]=="completed" for r in rows),
          "failed_calls": sum(r["status"]=="failed" for r in rows),
          "completed_pipelines": len(finals), "updates": 0, "local_model_loads": 0,
          "rows": rows,
          "interpretation": "Failed transports are missing model outcomes, not zero rewards. Draft correctness is not final pipeline correctness."}
(B / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))

