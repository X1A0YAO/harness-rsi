"""CPU-only outcome audit; no model loads or network requests."""
import json, importlib.util
from pathlib import Path
B=Path(__file__).resolve().parent
ROOT=B.parents[1]
spec=importlib.util.spec_from_file_location("contracts", ROOT/"bottleneck_diagnostics/output_semantics_contract_v1/contracts.py")
contract=importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)
plan=json.loads((B/"RUN_PLAN.json").read_text())
gold={t["id"]:t["gold"] for t in plan["tasks"]}
rows=[]
for p in sorted(B.glob("*_result.json")):
    r=json.loads(p.read_text())
    item={k:r[k] for k in ("task_id","harness","stage")}
    item.update(status=r["result"]["status"],error=r["result"].get("error"))
    if item["stage"]=="review" and item["status"]=="completed":
        packet=contract.answer_value(r["result"]["answer"],role="EXECUTOR_VALUE")
        metric=contract._metric.score(packet["rendered"] if packet["accepted"] else "",contract._metric.parse_number(gold[item["task_id"]]))
        item.update(strict=packet["accepted"],correct=bool(metric["numeric_correct"]))
    rows.append(item)
gate=json.loads((B/"authenticated_probe.json").read_text())
result={"task_calls":len(rows),"completed_task_calls":sum(r["status"]=="completed" for r in rows),
        "completed_pipelines":sum(r["stage"]=="review" and r["status"]=="completed" for r in rows),
        "gate_successes":len(gate),"gate_usage_total_tokens":sum(r["usage"]["total_tokens"] for r in gate),
        "task_accuracy":None,"paired_harness_delta":None,"updates":0,"proposer_loads":0,"rows":rows}
(B/"RESULTS.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))

