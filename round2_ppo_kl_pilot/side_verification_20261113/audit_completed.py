"""Independent CPU-only audit of already completed pilot records. Never trains."""
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"round2_ppo_kl_pilot"
sys.path.insert(0,str(ROOT))
import harness_rsi_4060_smoke as frozen
reference=json.loads((OUT/"reference_cache.json").read_text())
environment=json.loads((OUT/"environment.json").read_text())
assert hashlib.sha256((ROOT/"harness_rsi_ppo_kl_pilot.py").read_bytes()).hexdigest()==environment["source_sha256"]
expected={"S0":("scloo",None,0.),"S1":("scloo",.2,0.),"S2":("scloo",None,.02),
          "S3":("scloo",.2,.02),"O0":("outcome",None,0.),"O3":("outcome",.2,.02)}
STATES=list(itertools.product((0,1),repeat=2))
def load_lines(path): return [json.loads(line) for line in path.read_text().splitlines()]
def finite(x):
    if isinstance(x,float): assert math.isfinite(x)
    elif isinstance(x,dict):
        for v in x.values():finite(v)
    elif isinstance(x,list):
        for v in x:finite(v)
def area(rows):
    return sum((b["executor_conditions"]-a["executor_conditions"])*(a["J"]+b["J"])/2 for a,b in zip(rows,rows[1:]))

results=[]; seeds={}; max_loss_error=0.;max_kl_error=0.;boundary_sensitive=0
for file in sorted((OUT/"runs").glob("seed*/*/summary.json")):
    folder=file.parent
    summary=json.loads(file.read_text()); config=json.loads((folder/"config.json").read_text())
    epochs=load_lines(folder/"epochs.jsonl");rollouts=load_lines(folder/"rollouts.jsonl");curve=load_lines(folder/"curve.jsonl")
    finite([summary,config,epochs,rollouts,curve])
    arm=summary["arm"];method,eps,beta=expected[arm]
    assert (config["method"],config["clip_epsilon"],config["beta"])==(method,eps,beta)
    assert config["K"]==4 and config["G"]==4 and config["revision"]==reference["revision"]
    assert summary["reference_hash"]==config["reference_hash"]==reference["hash"]
    assert len(epochs)==summary["optimizer_updates"]==4*summary["groups"]
    assert len(rollouts)==summary["groups"]
    per_group=8 if method=="scloo" else 4
    assert summary["executor_conditions"]==len(rollouts)*per_group
    previous=config["initial"];effective_epochs=0
    for rollout in rollouts:
        state=tuple(rollout["state"]);g=rollout["group"]
        actions=rollout["bundles"];a=rollout["advantages"];active=rollout["active_mask"]
        returns=[frozen.reward(state,tuple(action)) for action in actions]
        assert all(abs(x-y)<1e-12 for x,y in zip(returns,rollout["returns"]))
        assert hashlib.sha256(struct.pack("<8f",*(v for row in rollout["old_logp"] for v in row))).hexdigest()==rollout["old_logp_hash"]
        if method=="scloo":
            assert len(rollout["selected_deletion_indices"])==4
            for i,action in enumerate(actions):
                j=rollout["selected_deletion_indices"][i];deleted=list(action);deleted[j]=None
                assert sum(active[i])==1 and active[i][j]
                assert a[i][1-j]==0 and abs(a[i][j]-2*(returns[i]-frozen.reward(state,tuple(deleted))))<1e-6
        else:
            mean=sum(returns)/4;sd=math.sqrt(sum((v-mean)**2 for v in returns)/4)
            assert all(abs(a[i][j]-(returns[i]-mean)/(sd+1e-6))<1e-6 for i in range(4) for j in range(2))
        sid=STATES.index(state)
        for e in epochs[(g-1)*4:g*4]:
            assert e["executor_conditions"]==g*per_group and e["old_logp_hash"]==rollout["old_logp_hash"]
            assert all(e[k] for k in ("old_cache_detached","rollouts_reused_no_new_conditions","reference_detached_unchanged"))
            assert e["clipped_gradient_norm"]<=1.00001 and not e["nonfinite"]
            if e["epoch"]==1:
                assert e["first_epoch_clip_agreement"]["loss_difference"]==0
                assert e["first_epoch_clip_agreement"]["max_logit_gradient_difference"]==0
            logp=previous["log_probabilities"][sid]
            ratios=[[math.exp(logp[j][action[j]]-rollout["old_logp"][i][j]) for j in (0,1)] for i,action in enumerate(actions)]
            pg=0.;flags=[]
            for i,j in itertools.product(range(4),range(2)):
                r=ratios[i][j];adv=a[i][j]
                pg+=r*adv if eps is None else min(r*adv,min(max(r,1-eps),1+eps)*adv)
                if active[i][j]:flags.append((adv>0 and r>1.2)or(adv<0 and r<.8))
            loss_error=abs(-pg/4-e["policy_loss"]);max_loss_error=max(max_loss_error,loss_error)
            assert loss_error<2e-5
            near_boundary=any(abs(v-.8)<3e-6 or abs(v-1.2)<3e-6 for row in ratios for v in row)
            observed=e["pre_step_ratios"]["effective_objective_clipped_fraction"]
            inferred=sum(flags)/len(flags) if eps is not None else 0.
            if near_boundary:boundary_sensitive+=1
            else:assert abs(observed-inferred)<1e-7
            effective_epochs+=observed>0
            local_kl=sum(math.exp(logp[j][k])*(logp[j][k]-reference["log_probabilities"][sid][j][k]) for j,k in itertools.product(range(2),range(2)))/2
            kl_error=abs(local_kl-e["KL_local_pre_step_nats"]);max_kl_error=max(max_kl_error,kl_error)
            assert kl_error<2e-6
            assert abs(e["total_loss"]-e["policy_loss"]-beta*e["KL_local_pre_step_nats"])<2e-5
            current=e["post_step_policy"]
            for s,row in zip(STATES,current["states"]):
                probabilities=row["probabilities"]
                enum=sum(probabilities[0][x]*probabilities[1][y]*frozen.reward(s,(x,y)) for x,y in STATES)
                assert abs(enum-row["expected_reward"])<1e-12
            assert abs(sum(r["expected_reward"] for r in current["states"])/4-current["J"])<1e-12
            previous=current
    assert effective_epochs==summary["effective_clip_epochs"]
    assert abs(area(curve)-summary["AUC_J_vs_conditions"])<1e-10
    dense=[{"executor_conditions":0,"J":config["initial"]["J"]},*load_lines(folder/"groups.jsonl")]
    if summary["kind"]=="main":
        assert len(config["schedule"])==24 and all(config["schedule"].count(list(s))==6 for s in STATES)
        seeds.setdefault(summary["seed"],[]).append(config)
    results.append({"seed":summary["seed"],"arm":arm,"kind":summary["kind"],"status":"PASS",
        "epochs":len(epochs),"conditions":summary["executor_conditions"],"J":summary["final"]["J"],
        "effective_clip_epochs":effective_epochs,"nAUC_primary":summary["normalized_AUC"],
        "nAUC_dense_exploratory":area(dense)/summary["executor_conditions"]})
for seed,configs in seeds.items():
    assert len({c["initial_adapter_hash"] for c in configs})==1
    assert all(c["schedule"]==configs[0]["schedule"] for c in configs)
result={"status":"PASS","completed_runs":len(results),"run_checks":results,
    "max_policy_loss_reconstruction_error":max_loss_error,"max_local_KL_reconstruction_error":max_kl_error,
    "boundary_sensitive_epochs":boundary_sensitive,
    "scope":"CPU-only independent reconstruction of completed records; no model loading, optimizer, or training"}
target=Path(sys.argv[1])
assert not target.exists(),"Do not overwrite earlier audit snapshots"
target.write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!="run_checks"},indent=2))
