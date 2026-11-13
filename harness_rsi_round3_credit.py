"""Bounded K=1 on-policy credit experiment. No PPO clipping, KL or API."""
import os,sys,json,hashlib,random,time,argparse,traceback,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parent;OUT=ROOT/"round3_credit_assignment"
os.environ.update(HF_HOME=str(ROOT/".cache-round1/huggingface"),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DISABLE_TELEMETRY="1",CUBLAS_WORKSPACE_CONFIG=":4096:8",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(OUT))
from estimators import STATES,credits,policy_values
import harness_rsi_4060_smoke as base
import torch
REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ARMS={"O48":("O",48),"S48":("S",48),"F48":("F",48),"O144":("O",144),"S72":("S",72)}
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def append(p,x):
    with p.open("a") as f:f.write(json.dumps(x,allow_nan=False)+"\n")
def phash(params):return hashlib.sha256(b"".join(p.detach().float().cpu().numpy().tobytes() for p in params)).hexdigest()
def monitor(model,tok,ids):
    was=model.training;model.eval();probs=[]
    with torch.no_grad():
        for s in STATES:probs.append(torch.stack([base.choice_logits(model,tok,s,j,ids) for j in (0,1)]).double().softmax(-1).cpu().tolist())
    model.train(was);return policy_values(probs)
def run(model,tok,ids,initial,seed,arm,method,groups,kind):
    folder=OUT/"runs"/f"seed{seed}"/f"{arm}_{kind}";folder.mkdir(parents=True,exist_ok=False)
    params=[p for p in model.parameters() if p.requires_grad]
    assert all(p.is_cuda for p in params) and model.is_loaded_in_4bit
    with torch.no_grad():
        for p,v in zip(params,initial):p.copy_(v.to(p.device))
    start_hash=phash(params);assert start_hash==phash(initial)
    optimizer=torch.optim.AdamW(params,lr=1e-5)
    generator=torch.Generator(device="cuda").manual_seed(seed+1009);deletion=random.Random(seed+1000003)
    order=STATES.copy();random.Random(seed+2003).shuffle(order);schedule=(order*((groups+3)//4))[:groups]
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();t0=time.perf_counter();conditions=0
    initial_values=monitor(model,tok,ids);assert abs(initial_values["J"]-.07467462021197377)<1e-5
    config={"seed":seed,"arm":arm,"method":method,"groups":groups,"G":4,"K":1,"clip":None,"beta":0,"lr":1e-5,"revision":REV,"schedule":schedule,"initial_adapter_hash":start_hash,"initial":initial_values,"proposal_seed":seed+1009,"deletion_seed":seed+1000003,"state_seed":seed+2003}
    dump(folder/"config.json",config);curve=[{"group":0,"optimizer_updates":0,"conditions":0,"wall_seconds":0.,**initial_values}];append(folder/"curve.jsonl",curve[0])
    for g,s in enumerate(schedule,1):
        model.train();optimizer.zero_grad(set_to_none=True)
        logits=torch.stack([base.choice_logits(model,tok,s,j,ids) for j in (0,1)]);lp=logits.log_softmax(-1)
        with torch.no_grad():actions=torch.stack([torch.multinomial(lp[j].exp(),4,replacement=True,generator=generator) for j in (0,1)],1)
        bundles=actions.cpu().tolist();selected=[deletion.randrange(2) for _ in range(4)] if method=="S" else []
        credit=credits(s,bundles,method,selected);conditions+=credit["conditions"]
        w=torch.tensor(credit["weights"],device="cuda").detach();loss=-(lp.gather(1,actions.T).T*w).sum()/4
        logit_grad=torch.autograd.grad(loss,logits,retain_graph=True)[0]
        expected=-((actions.float()-lp.detach().exp()[:,1])*w).sum(0)/4
        mismatch=float((logit_grad[:,1]-expected).abs().max());assert mismatch<4e-7
        assert torch.isfinite(loss);loss.backward()
        raw=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        post=torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for p in params if p.grad is not None]))
        optimizer.step();torch.cuda.synchronize()
        row={"group":g,"optimizer_updates":g,"state":s,"actions":bundles,"selected_J":selected,"selection_probability":.5 if method=="S" else None,**credit,"conditions_total":conditions,"sampling_log_probabilities":lp.detach().cpu().tolist(),"loss":float(loss.detach()),"raw_gradient_norm":float(raw),"clipped_gradient_norm":float(post),"logit_gradient_error":mismatch,"coefficient_rms":float(w.square().mean().sqrt()),"active_coefficient_rms":float(w[torch.tensor(credit["active_mask"],device="cuda")].square().mean().sqrt()),"wall_seconds":time.perf_counter()-t0,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),"cuda":True}
        append(folder/"steps.jsonl",row)
        if g%4==0 or g==groups:
            snapshot=monitor(model,tok,ids);point={"group":g,"optimizer_updates":g,"conditions":conditions,"wall_seconds":time.perf_counter()-t0,**snapshot}
            curve.append(point);append(folder/"curve.jsonl",point)
    assert conditions==groups*{"O":4,"S":8,"F":12}[method]
    model.save_pretrained(folder/"adapter")
    summary={"seed":seed,"arm":arm,"method":method,"kind":kind,"groups":groups,"optimizer_updates":groups,"conditions":conditions,"initial_J":initial_values["J"],"final":curve[-1],"training_monitor_seconds":time.perf_counter()-t0,"peak_allocated_bytes":torch.cuda.max_memory_allocated(),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),"initial_adapter_hash":start_hash,"final_adapter_hash":phash(params),"status":"PASS"}
    dump(folder/"summary.json",summary);print("PASS",seed,arm,kind,"J",summary["final"]["J"],"seconds",summary["training_monitor_seconds"],flush=True);return summary
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--seed",type=int,choices=(42,43,44),required=True);args=parser.parse_args();seed=args.seed
    assert json.loads((OUT/"STAGE_A_GATE.json").read_text())["status"]=="PASS"
    if seed!=42:assert json.loads((OUT/"SEED42_GATE.json").read_text())["additional_seeds_allowed"]
    manifest=OUT/f"manifest_seed{seed}.json";assert not manifest.exists();records=[]
    try:
        torch.manual_seed(seed);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True,warn_only=True)
        model,tok=base.init_model("Qwen/Qwen3-1.7B",8,REV);ids=base.action_ids(tok)
        initial=[p.detach().cpu().clone() for p in model.parameters() if p.requires_grad]
        dump(OUT/f"environment_seed{seed}.json",{"python":sys.version,"packages":{n:importlib.metadata.version(n) for n in ("torch","transformers","peft","accelerate","bitsandbytes")},"gpu":torch.cuda.get_device_name(0),"cuda":torch.version.cuda,"allocator":os.environ["PYTORCH_CUDA_ALLOC_CONF"],"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"estimator_sha256":hashlib.sha256((OUT/"estimators.py").read_bytes()).hexdigest(),"action_ids":ids})
        if seed==42:
            for m in ("O","F","S"):
                r=run(model,tok,ids,initial,seed,m,m,4,"smoke");records.append(r);dump(manifest,records)
                assert r["conditions"]=={"O":16,"F":48,"S":32}[m]
            dump(OUT/"GPU_GATE.json",{"status":"PASS","groups_each":4,"O_conditions":16,"F_conditions":48,"S_conditions":32})
        start=time.perf_counter()
        for arm,(m,g) in ARMS.items():records.append(run(model,tok,ids,initial,seed,arm,m,g,"main"));dump(manifest,records)
        if seed==42:
            allowed=time.perf_counter()-start<=2700 and max(r["peak_reserved_bytes"] for r in records)<7*2**30
            dump(OUT/"SEED42_GATE.json",{"status":"PASS","additional_seeds_allowed":allowed,"seconds":time.perf_counter()-start,"rule":"five primary runs <=2700s and peak reserved <7GiB; fixed before GPU"})
        print("SEED COMPLETE",seed,flush=True)
    except BaseException:
        dump(manifest,records);(OUT/f"failure_seed{seed}.log").write_text(traceback.format_exc());raise
if __name__=="__main__":main()
