import copy,json,os,random,sys,time,traceback
from pathlib import Path
from .common import *

def main():
    plan=check();seed=int(sys.argv[1]);folder=OUT/f'seed{seed}'
    receipt=json.loads((folder/'admission.json').read_text());deadline=receipt['deadline']
    counts={'model_load_attempts':0,'model_loads':0,'optimizer_creations':0,'forward_attempts':0,'forwards':0,
            'backward_attempts':0,'backwards':0,'logit_derivatives':0,'update_attempts':0,'updates':0,
            'monitor_points':0,'reward_enumerations':0,'input_tokens':0,'cpu_history_maps':0}
    def event(name,**kw):append(folder/'events.jsonl',{'time':time.time(),'event':name,'counts':dict(counts),**kw})
    def used(p):return sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
    def guard(reserve=0):
        assert time.monotonic()<deadline,'Deadline'
        assert used(folder)+reserve+5*1024**2<=2*1024**3,'Seed disk cap'
        assert used(OUT)+reserve+5*1024**2<=6*1024**3,'Global disk cap'
    try:
        dump(folder/'worker_invocation.json',{'pid':os.getpid(),'seed':seed})
        old=json.loads((ROOT/'bottleneck_diagnostics/resource_load_v1/PLAN.json').read_text())
        for x in old['files']:
            p=Path(old['native_path'])/x['name'];assert p.stat().st_size==x['bytes'] and digest(p)==x['sha256']
        import importlib.metadata
        assert {k:importlib.metadata.version(k) for k in old['versions']}==old['versions']
        snap=host_snapshot();dump(folder/'before_import_admission.json',snap);assert headroom_gib(snap)>=12
        import torch,numpy as np
        from .math_cpu import maps,verify_update
        import bottleneck_diagnostics.resume_seed42_v1.runtime as rt
        from bottleneck_diagnostics.objectives import STATES,TARGETS,objective,analytic_gradient
        from bottleneck_diagnostics.endpoint_geometry_v1.geometry import weights
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
        torch.use_deterministic_algorithms(True,warn_only=True)
        def rng():return {'python':random.getstate(),'numpy':np.random.get_state(),'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
        def restore_rng(r):
            random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['cpu']);torch.cuda.set_rng_state_all(r['cuda'])
        def cpu(x):
            if torch.is_tensor(x):return x.detach().cpu().clone()
            if isinstance(x,dict):return {k:cpu(v) for k,v in x.items()}
            if isinstance(x,list):return [cpu(v) for v in x]
            if isinstance(x,tuple):return tuple(cpu(v) for v in x)
            return copy.deepcopy(x)
        def save(path,data):
            guard(160*1024**2)
            with path.open('xb') as f:torch.save(data,f)
            append(folder/'artifacts.jsonl',{'path':str(path.relative_to(OUT)),'bytes':path.stat().st_size,'sha256':digest(path)})
        guard();counts['model_load_attempts']+=1;event('model_load_started')
        model,tok=rt.original.init_model(old['native_path'],8,None);counts['model_loads']+=1
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for n,p in named]
        assert sum(p.numel() for p in params)==1605632 and all(p.is_cuda for p in model.parameters()) and model.is_loaded_in_4bit
        assert all(bool((p==0).all()) for n,p in named if 'lora_B' in n)
        ids=rt.original.action_ids(tok);assert ids==[15,16]
        init=[p.detach().cpu().clone() for p in params];initial_hash=rt.parameter_hash(params);initial_rng=rng()
        if seed==42:assert initial_hash==plan['initial_adapter_hash_rules']['42']
        def flat(values):return np.concatenate([p.detach().float().cpu().numpy().reshape(-1) for p in values])
        def hash_params():return rt.parameter_hash(params)
        layout=[{'name':n,'shape':list(p.shape),'numel':p.numel()} for n,p in named]
        dump(folder/'environment.json',{'seed':seed,'initial_hash':initial_hash,'layout':layout,'versions':old['versions'],
              'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,'nondeterminism':'original SDPA warn_only'})
        save(folder/'initial.pt',{'weights':init,'rng':initial_rng,'layout':layout})
        lengths=[int(tok.apply_chat_template([{'role':'user','content':rt.original.prompt(s,j)}],tokenize=True,
            add_generation_prompt=True,enable_thinking=False,return_tensors='pt').shape[-1]) for s in STATES for j in (0,1)]
        assert sum(lengths)==588
        def hook(m,a):
            guard();assert counts['forward_attempts']<10344
            counts['forward_attempts']+=1;event('forward_started')
        def posthook(m,a,result):counts['forwards']+=1;counts['input_tokens']+=73 if counts['forwards']%2 else 74
        model.register_forward_pre_hook(hook);model.register_forward_hook(posthook)
        def backward(loss):
            guard();assert counts['backward_attempts']<1072
            counts['backward_attempts']+=1;event('backward_started');loss.backward();counts['backwards']+=1
        summary={}
        expected=json.loads((ROOT/'round3_credit_assignment/policy_points.json').read_text())['policies']['initial']
        expected_flat=np.array(expected)
        for arm in ('EXACT_J','CE'):
            af=folder/arm;af.mkdir()
            with torch.no_grad():
                for p,x in zip(params,init):p.copy_(x.to(p.device))
            restore_rng(initial_rng);assert hash_params()==initial_hash
            optimizer=torch.optim.AdamW(params,lr=1e-5);counts['optimizer_creations']+=1
            groups=copy.deepcopy(optimizer.param_groups)
            config={k:v for k,v in groups[0].items() if k!='params'}
            dump(af/'config.json',{'seed':seed,'method':arm,'optimizer':config,'initial_hash':initial_hash,'updates':512})
            accounting={'monitor_forward_pairs':0,'monitor_input_tokens':0,'monitor_reward_enumerations':0}
            def monitor(step):
                guard();point=rt.monitor(model,tok,ids,accounting,588)
                counts['monitor_points']+=1;counts['reward_enumerations']+=16
                point['margins']=[float(np.log(max(r[f'q{j}'],1e-300)/max(1-r[f'q{j}'],1e-300))) for r in point['states'] for j in (0,1)]
                append(af/'curve.jsonl',{'update':step,**point,'counts':dict(counts)})
                return point
            initial=monitor(0)
            assert np.max(np.abs(np.array([r['probabilities'] for r in initial['states']])-expected_flat))<=1e-5
            save(af/'checkpoint0.pt',{'weights':cpu(params),'optimizer':cpu(optimizer.state_dict()),'rng':rng(),'layout':layout})
            first=None
            for step in range(1,513):
                guard();model.train();optimizer.zero_grad(set_to_none=True)
                before=flat(params);before_hash=hash_params()
                logits=rt.forward_table(model,tok,ids);loss=objective(logits,arm)
                actual=torch.autograd.grad(loss,logits,retain_graph=True)[0];counts['logit_derivatives']+=1
                mismatch=float((actual-analytic_gradient(logits,arm)).abs().max());assert mismatch<=5e-7 and bool(torch.isfinite(loss))
                train_probs=logits.detach().double().softmax(-1).cpu().numpy();loss_value=float(loss.detach())
                backward(loss);raw=flat([p.grad for p in params]);assert np.isfinite(raw).all()
                probe=arm=='EXACT_J' and step-1 in plan['diagnostic_pre_update_steps']
                if probe:
                    pf=af/f'probe{step-1}';pf.mkdir();old_rng=rng();old_state=cpu(optimizer.state_dict())
                    save(pf/'before.pt',{'weights':cpu(params),'optimizer':old_state,'rng':old_rng,'layout':layout,'raw_gradient':raw})
                    G=np.empty((8,len(raw)),np.float32)
                    for i,(s,j) in enumerate([(s,j) for s in STATES for j in (0,1)]):
                        model.zero_grad(set_to_none=True);z=rt.original.choice_logits(model,tok,s,j,ids)
                        pp=z.detach().double().softmax(-1).cpu().numpy();assert np.max(np.abs(pp-train_probs.reshape(8,2)[i]))<=1e-5
                        label=TARGETS[i//2][j];backward(z[label]-z[1-label]);G[i]=flat([p.grad for p in params])
                    assert hash_params()==before_hash
                    assert all(torch.equal(old_state['state'][k][n],v) if torch.is_tensor(v) else old_state['state'][k][n]==v for k,d in cpu(optimizer.state_dict())['state'].items() for n,v in d.items())
                    off=0
                    for p in params:
                        p.grad=torch.from_numpy(raw[off:off+p.numel()].copy()).reshape(p.shape).to(p.device);off+=p.numel()
                    assert np.array_equal(flat([p.grad for p in params]),raw);restore_rng(old_rng)
                    q=[train_probs[i//2,i%2,TARGETS[i//2][i%2]] for i in range(8)]
                    w=np.array(weights(q)['J']);reconstructed=-(w@G.astype(np.float64))
                    error=float(np.linalg.norm(reconstructed-raw)/max(np.linalg.norm(raw),1e-30))
                    cosine=float(np.dot(reconstructed,raw)/max(np.linalg.norm(reconstructed)*np.linalg.norm(raw),1e-30))
                    save(pf/'gradients.pt',{'G':G,'raw':raw,'weights':w,'probabilities':train_probs})
                    dump(pf/'gradient_gate.json',{'relative_l2':error,'cosine':cosine})
                    assert error<=.05 and cosine>=.995,'Combined / per-pair gradient gate failed'
                raw_norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True));h=flat([p.grad for p in params])
                assert np.isfinite(h).all() and np.linalg.norm(h)<=1.00001
                if probe:
                    ms=[];vs=[]
                    for p in params:
                        st=optimizer.state.get(p,{})
                        assert not st or int(st['step'])==step-1
                        ms.append(st['exp_avg'] if st else torch.zeros_like(p));vs.append(st['exp_avg_sq'] if st else torch.zeros_like(p))
                    directions=maps(before,h,flat(ms),flat(vs),step-1);counts['cpu_history_maps']+=4
                    save(pf/'clipped_and_maps.pt',{'h':h,'directions':directions})
                assert counts['update_attempts']<1024;counts['update_attempts']+=1;event('optimizer_step_started',arm=arm,step=step)
                optimizer.step();counts['updates']+=1;torch.cuda.synchronize()
                after=flat(params);delta=after.astype(float)-before.astype(float)
                assert np.isfinite(after).all()
                clip_scale=min(1.,1./(raw_norm+1e-6))
                append(af/'steps.jsonl',{'step_before':step-1,'step_after':step,'counts':dict(counts),'loss_pre':loss_value,
                    'raw_gradient_norm':raw_norm,'clip_scale':clip_scale,'clipped_gradient_norm':float(np.linalg.norm(h)),
                    'actual_update_norm':float(np.linalg.norm(delta)),
                    'cosine_negative_loss_gradient_update':float(np.dot(-raw,delta)/max(np.linalg.norm(raw)*np.linalg.norm(delta),1e-30)),
                    'theta_before_sha256':before_hash,'theta_after_sha256':hash_params(),'optimizer_step':step,
                    'max_logit_gradient_error':mismatch,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                    'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'time':time.time()})
                if probe:
                    save(pf/'after.pt',{'weights':cpu(params),'optimizer':cpu(optimizer.state_dict()),'rng':rng(),'layout':layout})
                    chk=verify_update(before,directions['H'],after);dump(pf/'update_gate.json',chk)
                    assert chk['coordinate_ok'] and chk['relative_l2']<=.01 and chk['relative_update']>1e-12,'AdamW displacement gate failed'
                    K=G.astype(float)@G.astype(float).T;norms=np.sqrt(np.diag(K));response={}
                    for n,d in {'raw':-raw.astype(float),**directions,'actual':delta}.items():
                        r=G.astype(float)@d;dn=np.linalg.norm(d)
                        response[n]={'response':r.tolist(),'cosine':(r/(norms*max(dn,1e-30))).tolist(),'norm':float(dn)}
                    dump(pf/'geometry.json',{'gram':K.tolist(),'projections':response,
                        'raw_reconstructed_response':(K@w).tolist(),'cauchy_error_bound':(norms*np.linalg.norm(reconstructed-raw)).tolist()})
                    del G,directions,reconstructed,old_state
                if step in plan[arm+'_monitor_steps']:
                    point=monitor(step)
                    if point['positive_control_checkpoint'] and first is None:first=step
                    if probe:dump(pf/'observed_after.json',{'pre_probabilities':train_probs.tolist(),'post':point})
                if arm=='CE' and step in (16,48,128,256,512):save(af/f'checkpoint{step}.pt',{'weights':cpu(params),'optimizer':cpu(optimizer.state_dict()),'rng':rng(),'layout':layout})
                event('step_completed',arm=arm,step=step)
            guard(20*1024**2);model.save_pretrained(af/'adapter')
            summary[arm]={'status':'COMPLETE','updates':512,'final':point,'first_success':first,'final_parameter_hash':hash_params()}
            dump(af/'summary.json',summary[arm]);del optimizer
        assert counts['updates']==1024 and counts['forwards']==10344 and counts['backwards']==1072
        assert counts['monitor_points']==263 and counts['reward_enumerations']==4208 and counts['input_tokens']==760284
        dump(folder/'result.json',{'status':'PASS_SEED','seed':seed,'arms':summary,'counts':counts})
    except BaseException:
        dump(folder/'failure.json',{'traceback':traceback.format_exc(),'counts':counts,'no_retry':True})
        raise

if __name__=='__main__':main()
