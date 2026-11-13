"""Read saved experiment outputs only. No Torch, model loading or reward calls."""
import hashlib,json,csv,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;OUT=ROOT/"paper"
exact_path=ROOT/"round3_credit_assignment/gradient_exact.json"
exact=json.loads(exact_path.read_text());initial={r["method"]:r for r in exact["uniform_aggregates"] if r["policy"]=="initial"}
assert set(initial)=={"O","F","S"}
for policy in {r["policy"] for r in exact["uniform_aggregates"]}:
    v={r["method"]:r["within_state_trace_mean"] for r in exact["uniform_aggregates"] if r["policy"]==policy}
    assert v["F"]<v["S"]<v["O"]
rows=list(csv.DictReader((ROOT/"round3_credit_assignment/learning_results.csv").open()))
assert {r["seed"] for r in rows}=={"42"} and len(rows)==5
r={v["arm"]:v for v in rows}
assert all(int(r[a]["conditions"])==576 for a in ("F48","O144","S72"))
summary={"status":"PASS_EXISTING_EVIDENCE_ONLY","read_only":True,"new_training":False,"new_reward_queries":0,
    "initial_conditional_variances":{m:v["within_state_trace_mean"] for m,v in initial.items()},
    "initial_variance_ratios":{"O_over_F":initial["O"]["within_state_trace_mean"]/initial["F"]["within_state_trace_mean"],"S_over_F":initial["S"]["within_state_trace_mean"]/initial["F"]["within_state_trace_mean"]},
    "complete_training_seeds":[42],"equal576_final_J":{a:float(r[a]["final_J"]) for a in ("O144","S72","F48")},
    "equal576_nAUC":{a:float(r[a]["nAUC_full"]) for a in ("O144","S72","F48")},"raw_gradient_diagnostics":[]}
for arm in r:
    steps=[json.loads(x) for x in (ROOT/f"round3_credit_assignment/runs/seed42/{arm}_main/steps.jsonl").read_text().splitlines()]
    norms=[s["raw_gradient_norm"] for s in steps]
    summary["raw_gradient_diagnostics"].append({"arm":arm,"updates":len(steps),"norm_clip_active_updates":sum(n>1 for n in norms),"zero_immediate_gradient_updates":sum(n==0 for n in norms),"raw_norm_min":min(norms),"raw_norm_max":max(norms)})
summary["state_component_diagnostics"]=[]
for arm in r:
    folder=ROOT/f"round3_credit_assignment/runs/seed42/{arm}_main"
    before=json.loads((folder/"config.json").read_text())["initial"]["states"]
    after=json.loads((folder/"summary.json").read_text())["final"]["states"]
    improved=sum(b[k]>a[k] for a,b in zip(before,after) for k in ("q0","q1"))
    shifts=[b["probabilities"][0][0]-a["probabilities"][0][0] for a,b in zip(before,after)]
    def discrimination(states):
        return statistics.mean(v["probabilities"][0][1] for v in states if v["state"][0]^v["state"][1])-statistics.mean(v["probabilities"][0][1] for v in states if not(v["state"][0]^v["state"][1]))
    assert improved==4 and all(v>0 for v in shifts)
    summary["state_component_diagnostics"].append({"arm":arm,"improved_correct_probability_pairs":improved,"total_pairs":8,"PROMPT_probability_zero_shifts_by_state":shifts,"PROMPT_discrimination_initial":discrimination(before),"PROMPT_discrimination_final":discrimination(after)})
paths=[exact_path,ROOT/"round3_credit_assignment/learning_results.csv",ROOT/"round3_credit_assignment/AUDIT.json",ROOT/"round3_credit_assignment/INTERRUPTION_STATUS.json",ROOT/"round2_ppo_kl_pilot/paired_effects.json"]
for arm in r:paths += [ROOT/f"round3_credit_assignment/runs/seed42/{arm}_main/config.json",ROOT/f"round3_credit_assignment/runs/seed42/{arm}_main/summary.json"]
summary["input_sha256"]={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(OUT/"VERIFIED_EVIDENCE.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
