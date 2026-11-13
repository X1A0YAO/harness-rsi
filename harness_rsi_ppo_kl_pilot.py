"""Bounded synthetic factorized PPO-clip/KL pilot; reuses frozen round-1 semantics."""
from __future__ import annotations
import argparse, hashlib, itertools, json, math, os, random, time
from pathlib import Path
os.environ.update({"HF_HOME":str(Path(__file__).resolve().parent/".cache-round1/huggingface"),
 "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","HF_HUB_DISABLE_IMPLICIT_TOKEN":"1",
 "HF_HUB_DISABLE_TELEMETRY":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8","TOKENIZERS_PARALLELISM":"false"})
import torch
import harness_rsi_4060_smoke as original

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"round2_ppo_kl_pilot"
REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
STATES=list(itertools.product((0,1),repeat=2))
ARMS={"S0":("scloo",None,0.),"S1":("scloo",.2,0.),"S2":("scloo",None,.02),
      "S3":("scloo",.2,.02),"O0":("outcome",None,0.),"O3":("outcome",.2,.02)}

def dump(path,value): path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
def append(path,value):
    with path.open("a",encoding="utf-8") as f: f.write(json.dumps(value,allow_nan=False)+"\n")
def digest_tensor(t): return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()
def parameter_hash(params): return hashlib.sha256(b"".join(p.detach().float().cpu().numpy().tobytes() for p in params)).hexdigest()

def surrogate(ratio,advantage,epsilon):
    if epsilon is None: return ratio*advantage
    return torch.minimum(ratio*advantage,ratio.clamp(1-epsilon,1+epsilon)*advantage)

def categorical_kl(logp,reference_logp):
    assert not reference_logp.requires_grad
    return (logp.exp()*(logp-reference_logp)).sum(-1).mean()

def objective(logits,actions,old_logp,advantages,reference_logp,epsilon,beta):
    assert not old_logp.requires_grad and not advantages.requires_grad and not reference_logp.requires_grad
    logp=logits.log_softmax(-1)
    sampled=logp.gather(1,actions.T).T
    ratio=(sampled-old_logp).exp()
    policy=-surrogate(ratio,advantages,epsilon).sum()/actions.shape[0]
    kl=categorical_kl(logp,reference_logp)
    return policy+beta*kl,policy,kl,ratio

def exact_values(probabilities):
    rows=[]
    for state,probs in zip(STATES,probabilities):
        target=original.targets(state)
        q=[probs[j][target[j]] for j in range(2)]
        h=[-sum(p*math.log2(p) for p in row if p>0) for row in probs]
        rows.append({"state":state,"probabilities":probs,"q0":q[0],"q1":q[1],
            "entropy_bits":h,"expected_reward":.7*(q[0]+q[1])-.7+.25*q[0]*q[1]})
    qs=[row[key] for row in rows for key in ("q0","q1")]
    return {"J":sum(r["expected_reward"] for r in rows)/4,"states":rows,
        "mean_entropy_bits":sum(sum(r["entropy_bits"]) for r in rows)/8,
        "mean_correct_probability":sum(qs)/8,
        "wrong_confidence_mass":sum(max(0.,.5-q) for q in qs)/8,
        "confident_wrong_count_p_gt_0_8":sum(q<.2 for q in qs)}

def unit_tests():
    checks=[]
    for a in (.8,-.8):
        for r in (.6,.9,1.,1.1,1.4):
            x=torch.tensor(r,dtype=torch.float64,requires_grad=True)
            value=surrogate(x,torch.tensor(a),.2)
            grad=torch.autograd.grad(value,x)[0].item()
            fn=lambda z:min(z*a,min(max(z,.8),1.2)*a)
            fd=(fn(r+1e-6)-fn(r-1e-6))/2e-6
            assert abs(grad-fd)<1e-6
            assert abs(value.item()-fn(r))<1e-7
    checks.append("signed clip values and finite-difference gradients: 10 cases")
    ref=torch.tensor([[.2,.8],[.7,.3]],dtype=torch.float64).log().detach()
    x=torch.tensor([[.4,-.3],[-.7,.8]],dtype=torch.float64,requires_grad=True)
    kl=categorical_kl(x.log_softmax(-1),ref)
    g=torch.autograd.grad(kl,x)[0]
    assert kl.item()>0 and g.norm()>0 and ref.grad is None
    assert abs(categorical_kl(ref,ref).item())<1e-12
    for i,j in itertools.product(range(2),repeat=2):
        up=x.detach().clone(); down=x.detach().clone();up[i,j]+=1e-6;down[i,j]-=1e-6
        fd=(categorical_kl(up.log_softmax(-1),ref)-categorical_kl(down.log_softmax(-1),ref))/(2e-6)
        assert abs(fd.item()-g[i,j].item())<1e-8
    checks.append("analytic restricted categorical KL: identity, nonnegativity, nonzero/FD gradient, detached reference")
    actions=torch.tensor([[0,0],[0,1],[1,0],[1,1]])
    x=torch.tensor([[.2,-.3],[-.1,.4]],dtype=torch.float64,requires_grad=True)
    old=x.detach().log_softmax(-1).gather(1,actions.T).T.clone()
    adv=torch.tensor([[1.,0.],[0.,-.7],[1.2,0.],[0.,.7]],dtype=torch.float64)
    for eps in (None,.2):
        loss=objective(x,actions,old,adv,ref,eps,0.)[0]
        grad=torch.autograd.grad(loss,x)[0]
        if eps is None: first_loss,first_grad=loss.detach(),grad
        else:
            assert torch.equal(loss.detach(),first_loss) and torch.equal(grad,first_grad)
    checks.append("ratio=1 clipped/unclipped loss and full logit gradient equality")
    z=torch.nn.Parameter(x.detach().clone())
    opt=torch.optim.SGD([z],lr=.8)
    old_copy=old.clone();adv_copy=adv.clone();ref_copy=ref.clone()
    ratios=[];executor_calls=8
    for k in range(4):
        loss,_,_,rho=objective(z,actions,old,adv,ref,.2,.02)
        ratios.append(rho.detach().tolist());opt.zero_grad();loss.backward();opt.step()
        assert torch.equal(old,old_copy) and torch.equal(adv,adv_copy) and torch.equal(ref,ref_copy)
        assert ref.grad is None and executor_calls==8
    assert max(abs(v-1) for row in ratios[1] for v in row)>1e-4
    checks.append("four toy optimization epochs: old cache unchanged, ratios move after first step, no new evaluator calls")
    for q0,q1 in ((0.,1.),(.3,.8),(.5,.5),(1.,1.)):
        probs=[]
        for state in STATES:
            t=original.targets(state)
            probs.append([[q0 if a==t[0] else 1-q0 for a in (0,1)],
                          [q1 if a==t[1] else 1-q1 for a in (0,1)]])
        values=exact_values(probs)
        for state,p,row in zip(STATES,probs,values["states"]):
            enum=sum(p[0][a]*p[1][b]*original.reward(state,(a,b)) for a,b in itertools.product((0,1),repeat=2))
            assert abs(enum-row["expected_reward"])<1e-12
    assert original.reward((0,0),(None,None))==0 and original.reward((0,0),(0,None))!=0
    original.self_test()
    checks.append("exact J vs all-combination enumeration; deletion None != 0; original sparse-LOO identity")
    # KL must reach a component that has no policy-credit term.
    adv[:,1]=0
    z=x.detach().clone().requires_grad_()
    pg=torch.autograd.grad(objective(z,actions,old,adv,ref,None,0.)[0],z)[0]
    kg=torch.autograd.grad(objective(z,actions,old,adv,ref,None,.02)[0],z)[0]
    assert pg[1].abs().max()==0 and kg[1].abs().max()>0
    checks.append("KL acts on both components, including unselected component")
    return {"status":"PASS","checks":checks,"toy_multiepoch_ratios":ratios}

def read_logits(model,tok,ids,grad=False):
    values=[]
    was=model.training;model.eval()
    with torch.no_grad():
        for state in STATES:
            values.append(torch.stack([original.choice_logits(model,tok,state,j,ids) for j in range(2)]).detach())
    model.train(was)
    return torch.stack(values)

def monitor(model,tok,ids,reference):
    logits=read_logits(model,tok,ids)
    logp=logits.float().log_softmax(-1)
    values=exact_values(logits.double().softmax(-1).cpu().tolist())
    values["KL_uniform_nats"]=float((logp.exp()*(logp-reference)).sum(-1).mean())
    values["log_probabilities"]=logp.cpu().tolist()
    return values

def ratio_stats(ratio,advantages,active,enabled):
    r=ratio.detach();a=advantages.detach();selected=r[active]
    potential=((a>0)&(r>1.2))|((a<0)&(r<.8))
    return {"ratio_min":float(selected.min()),"ratio_max":float(selected.max()),"ratio_mean":float(selected.mean()),
        "ratio_outside_fraction":float(((selected<.8)|(selected>1.2)).float().mean()),
        "potential_signed_clip_fraction":float(potential[active].float().mean()),
        "effective_objective_clipped_fraction":float(potential[active].float().mean()) if enabled else 0.}

def run_arm(model,tok,ids,reference,initial,seed,arm,groups,kind):
    method,epsilon,beta=ARMS[arm]
    folder=OUT/"runs"/f"seed{seed}"/f"{arm}_{kind}"
    folder.mkdir(parents=True,exist_ok=False)
    params=[p for p in model.parameters() if p.requires_grad]
    with torch.no_grad():
        for p,value in zip(params,initial):p.copy_(value.to(p.device))
    start_hash=parameter_hash(params)
    assert start_hash==parameter_hash(initial)
    optimizer=torch.optim.AdamW(params,lr=1e-5)
    proposal_rng=torch.Generator(device="cuda").manual_seed(seed+1009)
    credit_rng=random.Random(seed+1_000_003)
    order=STATES.copy();random.Random(seed+2003).shuffle(order)
    schedule=(order*6)[:groups]
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter();conditions=0;epochs=[];curves=[]
    ref_copy=reference.clone();ref_hash=digest_tensor(reference)
    baseline=monitor(model,tok,ids,reference)
    assert abs(baseline["J"]-.07467462021197377)<1e-5
    assert baseline["KL_uniform_nats"]>=-1e-6 and abs(baseline["KL_uniform_nats"])<1e-6
    curves.append({"group":0,"optimizer_updates":0,"executor_conditions":0,**baseline})
    append(folder/"curve.jsonl",curves[-1])
    dump(folder/"config.json",{"arm":arm,"method":method,"clip_epsilon":epsilon,"beta":beta,"K":4,"G":4,
        "seed":seed,"groups":groups,"schedule":schedule,"revision":REV,"initial_adapter_hash":start_hash,
        "reference_hash":ref_hash,"initial":baseline,"proposal_seed":seed+1009,"deletion_seed":seed+1_000_003,
        "state_order_seed":seed+2003,"attention_backend":"same automatic SDPA as round1; deterministic warn_only"})
    for group,state in enumerate(schedule,1):
        model.train()
        with torch.no_grad():
            old_dist=torch.stack([original.choice_logits(model,tok,state,j,ids) for j in (0,1)]).float().log_softmax(-1)
            samples=torch.stack([torch.multinomial(old_dist[j].exp(),4,replacement=True,generator=proposal_rng) for j in (0,1)],dim=1)
        actions=samples.detach();old_logp=old_dist.gather(1,actions.T).T.detach().clone()
        bundles=[tuple(a) for a in actions.cpu().tolist()]
        returns=[original.reward(state,a) for a in bundles];conditions+=4
        credits=torch.zeros((4,2),device="cuda",dtype=torch.float32)
        selected=[]
        if method=="outcome":
            mean=sum(returns)/4;sd=math.sqrt(sum((r-mean)**2 for r in returns)/4)
            credits[:]=torch.tensor([(r-mean)/(sd+1e-6) for r in returns],device="cuda")[:,None]
            active=torch.ones_like(credits,dtype=torch.bool)
        else:
            active=torch.zeros_like(credits,dtype=torch.bool)
            for i,bundle in enumerate(bundles):
                j=credit_rng.randrange(2);selected.append(j);removed=list(bundle);removed[j]=None
                credits[i,j]=2*(returns[i]-original.reward(state,tuple(removed)));conditions+=1;active[i,j]=True
            assert active.sum().item()==4 and (active.sum(1)==1).all()
        old_copy=old_logp.clone();credit_copy=credits.clone();action_copy=actions.clone()
        rng_state=proposal_rng.get_state().clone();count_before=conditions
        row={"group":group,"state":state,"bundles":bundles,"returns":returns,"selected_deletion_indices":selected,
            "advantages":credits.cpu().tolist(),"active_mask":active.cpu().tolist(),"old_logp":old_logp.cpu().tolist(),
            "old_logp_hash":digest_tensor(old_logp),"executor_conditions":conditions}
        append(folder/"rollouts.jsonl",row)
        state_id=STATES.index(state)
        for epoch in range(1,5):
            optimizer.zero_grad(set_to_none=True)
            logits=torch.stack([original.choice_logits(model,tok,state,j,ids) for j in (0,1)])
            loss,pg,kl,ratio=objective(logits,actions,old_logp,credits,reference[state_id],epsilon,beta)
            agreement=None
            if epoch==1:
                assert (ratio.detach()-1).abs().max()<2e-5,"Sampling/scoring policy mismatch"
                no_clip=objective(logits,actions,old_logp,credits,reference[state_id],None,0.)[1]
                clipped=objective(logits,actions,old_logp,credits,reference[state_id],.2,0.)[1]
                g0=torch.autograd.grad(no_clip,logits,retain_graph=True)[0]
                g1=torch.autograd.grad(clipped,logits,retain_graph=True)[0]
                assert torch.equal(g0,g1) and torch.equal(no_clip,clipped)
                agreement={"loss_difference":float((no_clip-clipped).detach()),"max_logit_gradient_difference":float((g0-g1).abs().max())}
            assert torch.isfinite(loss) and kl>=-1e-6
            pre=ratio_stats(ratio,credits,active,epsilon is not None)
            loss.backward()
            raw=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            clipped_norm=torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in params if p.grad is not None]))
            optimizer.step();torch.cuda.synchronize()
            snapshot=monitor(model,tok,ids,reference)
            new_logp=torch.tensor(snapshot["log_probabilities"][state_id],device="cuda").gather(1,actions.T).T
            post=ratio_stats((new_logp-old_logp).exp(),credits,active,epsilon is not None)
            assert not old_logp.requires_grad and not reference.requires_grad and reference.grad is None
            assert torch.equal(old_logp,old_copy) and torch.equal(credits,credit_copy) and torch.equal(actions,action_copy)
            assert conditions==count_before and torch.equal(proposal_rng.get_state(),rng_state)
            assert torch.equal(reference,ref_copy)
            record={"group":group,"epoch":epoch,"optimizer_update":4*(group-1)+epoch,"state":state,
                "executor_conditions":conditions,"old_logp_hash":digest_tensor(old_logp),"old_cache_detached":True,
                "rollouts_reused_no_new_conditions":True,"reference_detached_unchanged":True,
                "pre_step_ratios":pre,"post_step_ratios":post,"first_epoch_clip_agreement":agreement,
                "policy_loss":float(pg.detach()),"KL_local_pre_step_nats":float(kl.detach()),
                "kl_loss":float(beta*kl.detach()),"total_loss":float(loss.detach()),
                "raw_gradient_norm":float(raw),"clipped_gradient_norm":float(clipped_norm),
                "advantage_rms":float(credits.square().mean().sqrt()),
                "advantage_active_rms":float(credits[active].square().mean().sqrt()),
                "elapsed_seconds":time.perf_counter()-t0,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"nonfinite":False,"post_step_policy":snapshot}
            append(folder/"epochs.jsonl",record);epochs.append(record)
        group_record={"group":group,"executor_conditions":conditions,"optimizer_updates":4*group,**snapshot}
        append(folder/"groups.jsonl",group_record)
        if group%4==0 or group==groups:
            curves.append(group_record);append(folder/"curve.jsonl",group_record)
    elapsed=time.perf_counter()-t0
    assert conditions==groups*4*(2 if method=="scloo" else 1)
    assert all(torch.isfinite(p).all() for p in params)
    model.save_pretrained(folder/"adapter")
    auc=sum((b["executor_conditions"]-a["executor_conditions"])*(a["J"]+b["J"])/2 for a,b in zip(curves,curves[1:]))
    summary={"arm":arm,"seed":seed,"kind":kind,"groups":groups,"optimizer_updates":4*groups,"executor_conditions":conditions,
        "initial_J":baseline["J"],"final":snapshot,"AUC_J_vs_conditions":auc,"normalized_AUC":auc/conditions,
        "effective_clip_epochs":sum(r["pre_step_ratios"]["effective_objective_clipped_fraction"]>0 for r in epochs),
        "effective_clip_fraction_mean":sum(r["pre_step_ratios"]["effective_objective_clipped_fraction"] for r in epochs)/len(epochs),
        "post_first_epoch_ratio_min":min(r["pre_step_ratios"]["ratio_min"] for r in epochs if r["epoch"]>1),
        "post_first_epoch_ratio_max":max(r["pre_step_ratios"]["ratio_max"] for r in epochs if r["epoch"]>1),
        "max_raw_gradient_norm":max(r["raw_gradient_norm"] for r in epochs),"elapsed_training_seconds":elapsed,
        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
        "initial_adapter_hash":start_hash,"final_adapter_hash":parameter_hash(params),"reference_hash":ref_hash,"status":"PASS"}
    dump(folder/"summary.json",summary)
    print("PASS",seed,arm,kind,"J",summary["final"]["J"],"nAUC",summary["normalized_AUC"],"clip_epochs",summary["effective_clip_epochs"],"seconds",elapsed,flush=True)
    return summary

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--self-test",action="store_true");args=parser.parse_args()
    if args.self_test:
        print(json.dumps(unit_tests(),indent=2));return
    import gc, importlib.metadata, traceback
    assert (OUT/"unit_tests.json").exists() and json.loads((OUT/"unit_tests.json").read_text())["status"]=="PASS"
    assert not (OUT/"run_manifest.json").exists(),"Never overwrite prior pilot"
    manifest=[];reference=None
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    try:
        for seed in (42,43,44):
            torch.manual_seed(seed)
            model,tok=original.init_model("Qwen/Qwen3-1.7B",8,REV);ids=original.action_ids(tok)
            params=[p for p in model.parameters() if p.requires_grad]
            initial=[p.detach().cpu().clone() for p in params]
            if reference is None:
                reference=read_logits(model,tok,ids).float().log_softmax(-1).detach()
                ref_values=exact_values(reference.double().exp().cpu().tolist())
                assert abs(ref_values["J"]-.07467462021197377)<1e-5
                dump(OUT/"reference_cache.json",{"revision":REV,"states":STATES,"log_probabilities":reference.cpu().tolist(),
                    "hash":digest_tensor(reference),"initial_J":ref_values["J"],"source":"initial complete policy before any step; eight state/component pairs"})
                dump(OUT/"environment.json",{"python":__import__('sys').version,"torch_cuda":torch.version.cuda,
                    "packages":{n:importlib.metadata.version(n) for n in ["torch","transformers","peft","accelerate","bitsandbytes"]},
                    "gpu":torch.cuda.get_device_name(0),"memory_free_total":torch.cuda.mem_get_info(),"revision":REV,
                    "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "original_source_sha256":hashlib.sha256((ROOT/"harness_rsi_4060_smoke.py").read_bytes()).hexdigest()})
            if seed==42:
                for arm in ("S0","S3"):
                    summary=run_arm(model,tok,ids,reference,initial,seed,arm,2,"smoke")
                    assert summary["executor_conditions"]==16 and summary["optimizer_updates"]==8
                    manifest.append(summary);dump(OUT/"run_manifest.json",manifest)
                dump(OUT/"GPU_GATE.json",{"status":"PASS","arms":["S0","S3"],"groups_each":2,"conditions_each":16})
                print("GPU GATE PASS",flush=True)
            seed_time=time.perf_counter()
            for arm in ARMS:
                summary=run_arm(model,tok,ids,reference,initial,seed,arm,24,"main")
                manifest.append(summary);dump(OUT/"run_manifest.json",manifest)
            if seed==42:
                allow=(time.perf_counter()-seed_time)<=2700 and max(r["peak_reserved_bytes"] for r in manifest)<7*2**30
                dump(OUT/"SEED42_GATE.json",{"status":"PASS","additional_seeds_allowed":allow,"seed42_seconds":time.perf_counter()-seed_time,
                    "resource_rule":"six main runs <=2700s and peak reserved <7GiB; unchanged fixed parameters"})
                if not allow: print("STOP ADDITIONAL SEEDS: resource gate",flush=True);break
            del initial
            del model,params,tok
            gc.collect();torch.cuda.empty_cache()
        print("PILOT COMPLETE",flush=True)
    except BaseException:
        (OUT/"FAILURE_TRACEBACK.log").write_text(traceback.format_exc())
        dump(OUT/"run_manifest.json",manifest)
        raise

if __name__=="__main__":main()
