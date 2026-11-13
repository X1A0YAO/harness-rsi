"""Descriptive summaries of saved pilot logs only; no model imports or training."""
import csv,json,statistics
from pathlib import Path
OUT=Path(__file__).resolve().parent
manifest=json.loads((OUT/"all_runs_manifest.json").read_text())
rows=[]
for run in manifest:
    if run["kind"]!="main":continue
    folder=OUT/"runs"/f"seed{run['seed']}"/f"{run['arm']}_main"
    epochs=[json.loads(s) for s in (folder/"epochs.jsonl").read_text().splitlines()]
    rollouts=[json.loads(s) for s in (folder/"rollouts.jsonl").read_text().splitlines()]
    config=json.loads((folder/"config.json").read_text())
    norms=[e["raw_gradient_norm"] for e in epochs]
    credits=[a for r in rollouts for av,mask in zip(r["advantages"],r["active_mask"]) for a,on in zip(av,mask) if on]
    q_final=[v[k] for v in run["final"]["states"] for k in ("q0","q1")]
    q_initial=[v[k] for v in config["initial"]["states"] for k in ("q0","q1")]
    rows.append({"seed":run["seed"],"arm":run["arm"],
        "raw_norm_min":min(norms),"raw_norm_median":statistics.median(norms),"raw_norm_max":max(norms),
        "gradient_clipped_epochs":sum(n>1 for n in norms),"zero_gradient_epochs":sum(n==0 for n in norms),
        "active_advantage_rms_mean":statistics.mean(e["advantage_active_rms"] for e in epochs),
        "all_entries_advantage_rms_mean":statistics.mean(e["advantage_rms"] for e in epochs),
        "zero_advantage_groups":sum(all(a==0 for av in r["advantages"] for a in av) for r in rollouts),
        "positive_active_credits":sum(a>0 for a in credits),"negative_active_credits":sum(a<0 for a in credits),
        "zero_active_credits":sum(a==0 for a in credits),"active_credit_min":min(credits),"active_credit_max":max(credits),
        "final_q_min":min(q_final),"final_q_max":max(q_final),
        "improved_state_component_pairs":sum(a>b for a,b in zip(q_final,q_initial)),
        "peak_wrong80_count":max(e["post_step_policy"]["confident_wrong_count_p_gt_0_8"] for e in epochs),
        "max_wrong_confidence_mass":max(e["post_step_policy"]["wrong_confidence_mass"] for e in epochs),
        "max_global_KL":max(e["post_step_policy"]["KL_uniform_nats"] for e in epochs),
        "min_J":min(e["post_step_policy"]["J"] for e in epochs),"max_J":max(e["post_step_policy"]["J"] for e in epochs)})
with (OUT/"telemetry_summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
by_arm={}
for arm in ("S0","S1","S2","S3","O0","O3"):
    rr=[r for r in rows if r["arm"]==arm]
    by_arm[arm]={"seeds":[r["seed"] for r in rr],
        "mean_active_advantage_rms":statistics.mean(r["active_advantage_rms_mean"] for r in rr),
        "mean_all_entries_advantage_rms":statistics.mean(r["all_entries_advantage_rms_mean"] for r in rr),
        "gradient_clipped_epochs_total":sum(r["gradient_clipped_epochs"] for r in rr),
        "zero_gradient_epochs_total":sum(r["zero_gradient_epochs"] for r in rr),
        "zero_advantage_groups_total":sum(r["zero_advantage_groups"] for r in rr),
        "raw_norm_min":min(r["raw_norm_min"] for r in rr),"raw_norm_max":max(r["raw_norm_max"] for r in rr),
        "final_q_min_across_seeds":min(r["final_q_min"] for r in rr),
        "max_wrong_confidence_mass":max(r["max_wrong_confidence_mass"] for r in rr),
        "max_global_KL":max(r["max_global_KL"] for r in rr)}
(OUT/"telemetry_summary.json").write_text(json.dumps(by_arm,indent=2))
print(json.dumps(by_arm,indent=2))
