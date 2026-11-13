"""CPU reference optimizer transforms on disposable copies, never a model."""
import copy,hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
B=Path(__file__).resolve().parent;ROOT=B.parents[1];START=time.monotonic()
OLD=ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/EXACT_J'
assert not (B/'RESULTS.json').exists()
torch.set_num_threads(1);assert not torch.cuda.is_initialized()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(4*1024**2),b''):h.update(x)
    return h.hexdigest()
assert sha(OLD/'probe16/before.pt')=='5e5da1d61d430c742c355eaff0cb4f271f943c4977c0079efb04feed8436dcd4'
assert sha(OLD/'config.json')=='9d7ce584e4c81aaeef4dcb24d7c5c6b2fcf41c6494e31ed79ff4d9a14c7a4591'
cfg=json.loads((OLD/'config.json').read_text())['optimizer']
assert cfg['lr']==1e-5 and cfg['betas']==[.9,.999] and cfg['eps']==1e-8 and cfg['weight_decay']==.01
assert not cfg['amsgrad'] and not cfg['maximize'] and not cfg['fused']
snap=torch.load(OLD/'probe16/before.pt',map_location='cpu',weights_only=False)
weights=snap['weights'];layout=snap['layout'];state=snap['optimizer'];raw=np.asarray(snap['raw_gradient'])
assert raw.dtype==np.float32 and raw.shape==(1605632,) and np.isfinite(raw).all()
ids=state['param_groups'][0]['params'];assert len(state['param_groups'])==1
assert len(weights)==len(layout)==len(ids) and len(set(ids))==len(ids)
assert set(state['state'])==set(ids)
assert all(x.dtype==torch.float32 and x.device.type=='cpu' for x in weights)
theta=np.concatenate([x.numpy().reshape(-1) for x in weights])
assert hashlib.sha256(theta.tobytes()).hexdigest()=='267bac393839099c5323eb42d118582fe7313f833bb5279a4c6618c1d968408c'
mom=[];var=[]
for x,record,ix in zip(weights,layout,ids):
    st=state['state'][ix]
    assert list(x.shape)==record['shape'] and x.numel()==record['numel']
    assert int(st['step'])==16 and st['exp_avg'].shape==x.shape and st['exp_avg_sq'].shape==x.shape
    assert bool(torch.isfinite(st['exp_avg']).all()) and bool(torch.isfinite(st['exp_avg_sq']).all()) and bool((st['exp_avg_sq']>=0).all())
    mom.append(st['exp_avg'].numpy().reshape(-1));var.append(st['exp_avg_sq'].numpy().reshape(-1))
m=np.concatenate(mom);v=np.concatenate(var)
def reference_clip():
    p=[torch.nn.Parameter(x.clone()) for x in weights];off=0
    for x in p:x.grad=torch.from_numpy(raw[off:off+x.numel()].copy()).reshape(x.shape);off+=x.numel()
    n=float(torch.nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True))
    h=np.concatenate([x.grad.numpy().reshape(-1) for x in p]);return n,h
norm,h=reference_clip();assert np.isfinite(h).all() and np.linalg.norm(h.astype(float))<=1.00001
def formula(th,g,mm,vv,t):
    th,g,mm,vv=[np.asarray(x,dtype=np.float64) for x in (th,g,mm,vv)]
    mn=.9*mm+.1*g;vn=.999*vv+.001*g*g
    adaptive=-1e-5*(mn/(1-.9**(t+1)))/(np.sqrt(vn/(1-.999**(t+1)))+1e-8)
    return adaptive-1e-7*th
tiny=[];tiny_param=torch.nn.Parameter(torch.tensor([.03,-.02,.001],dtype=torch.float64))
tiny_opt=torch.optim.AdamW([tiny_param],lr=1e-5)
for step in range(3):
    before=tiny_param.detach().numpy().copy();st=tiny_opt.state.get(tiny_param,{})
    mm=st['exp_avg'].numpy().copy() if st else np.zeros(3);vv=st['exp_avg_sq'].numpy().copy() if st else np.zeros(3)
    g=np.array([.2+.1*step,-.3,.01]);pred=formula(before,g,mm,vv,step)
    tiny_param.grad=torch.tensor(g,dtype=torch.float64);tiny_opt.step()
    err=float(np.max(abs(tiny_param.detach().numpy()-before-pred)));tiny.append(err);assert err<=1e-10
spec={'H':(m,v,16),'M0':(np.zeros_like(m),v,16),'V0':(m,np.zeros_like(v),16),
      'MV0':(np.zeros_like(m),np.zeros_like(v),16),'R':(np.zeros_like(m),np.zeros_like(v),0)}
directions={};rows=[];targets={};cpu_steps=0
def cosine(a,b):return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
for name,(mm,vv,t) in spec.items():
    assert time.monotonic()-START<170
    params=[torch.nn.Parameter(x.clone()) for x in weights]
    opt=torch.optim.AdamW(params,lr=1e-5)
    copied=copy.deepcopy(state);off=0
    for x,ix in zip(params,ids):
        x.grad=torch.from_numpy(h[off:off+x.numel()].copy()).reshape(x.shape)
        for field,flat in [('exp_avg',mm),('exp_avg_sq',vv)]:copied['state'][ix][field]=torch.from_numpy(flat[off:off+x.numel()].copy()).reshape(x.shape)
        copied['state'][ix]['step']=torch.tensor(float(t));off+=x.numel()
    opt.load_state_dict(copied);opt.step();cpu_steps+=1
    after=np.concatenate([x.detach().numpy().reshape(-1) for x in params])
    d=after.astype(float)-theta.astype(float);pred=formula(theta,h,mm,vv,t)
    # Reproduce the separate float32 decay stage before the adaptive addition.
    rounded=((theta*(1-1e-7)).astype(float)+pred+1e-7*theta.astype(float)).astype(np.float32)
    error=abs(rounded.astype(float)-after.astype(float));allowance=4*abs(np.spacing(after))+1e-10
    relative=float(np.linalg.norm(error)/max(np.linalg.norm(d),1e-30))
    assert np.all(error<=allowance) and relative<=.01
    assert np.isfinite(after).all() and np.linalg.norm(d)>0
    directions[name]=d
    if name in ('H','R'):targets[name]=after.copy()
    rows.append({'map':name,'old_step':t,'next_step':t+1,'delta_norm':float(np.linalg.norm(d)),
       'cosine_negative_saved_joint_gradient':cosine(-raw.astype(float),d),
       'loss_linear_change_saved_joint_gradient':float(raw.astype(float)@d),
       'formula_relative_displacement_error':relative,'formula_max_coordinate_error':float(error.max()),
       'all_coordinates_within_4ULP_plus_1e10':bool(np.all(error<=allowance))})
    del opt,params,copied,after,pred,rounded,error
assert cpu_steps==5
hn=np.linalg.norm(directions['H']);candidates={'H':targets['H']}
candidates['RAW_NORM_H']=(theta.astype(float)-hn*raw.astype(float)/np.linalg.norm(raw.astype(float))).astype(np.float32)
candidates['RESET_NORM_H']=(theta.astype(float)+hn*directions['R']/np.linalg.norm(directions['R'])).astype(np.float32)
rounding=[]
for name,target in candidates.items():
    for scale in (.1,1.):
        candidate=(theta.astype(float)+scale*(target.astype(float)-theta.astype(float))).astype(np.float32)
        d=candidate.astype(float)-theta.astype(float)
        err=abs(np.linalg.norm(d)/(scale*hn)-1);assert err<=.01
        rounding.append({'candidate':name,'scale':scale,'delta_norm':float(np.linalg.norm(d)),
          'relative_norm_error_from_matching':float(err),
          'cosine_negative_saved_joint_gradient':cosine(-raw.astype(float),d),
          'loss_linear_change_saved_joint_gradient':float(raw.astype(float)@d),
          'target_sha256':hashlib.sha256(candidate.tobytes()).hexdigest()})
assert all(np.array_equal(a.numpy(),b.numpy()) for a,b in zip(weights,snap['weights']))
with (B/'targets.npz').open('xb') as f:np.savez(f,**candidates)
with (B/'directions.npz').open('xb') as f:np.savez(f,**directions)
assert sum(x.stat().st_size for x in B.iterdir() if x.is_file())<160*1024**2
assert not torch.cuda.is_initialized()
result={'status':'PASS_CPU_REFERENCE_ONLY','maps':rows,'candidate_rounding':rounding,
 'map_cosines':{a:{b:cosine(directions[a],directions[b]) for b in directions} for a in directions},
 'raw_gradient_norm_float64':float(np.linalg.norm(raw.astype(float))),
 'CPU_clip_returned_norm':norm,'CPU_clipped_norm_float64':float(np.linalg.norm(h.astype(float))),
 'tiny_float64_max_error':max(tiny),'parameter_hash':hashlib.sha256(theta.tobytes()).hexdigest(),
 'counts':{'checkpoint_CPU_reads':1,'full_vector_CPU_reference_optimizer_steps':5,
  'tiny_CPU_reference_optimizer_steps':3,'models_instantiated':0,'model_forwards':0,'model_backwards':0,
  'GPU_calls':0,'training_updates':0,'paid_API_calls':0},
 'torch_version':torch.__version__,'cuda_initialized':torch.cuda.is_initialized(),
 'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (OLD/'probe16/before.pt',OLD/'config.json')},
 'data_sha256':{n:sha(B/n) for n in ('targets.npz','directions.npz')},
 'source_sha256':sha(Path(__file__)),'plan_sha256':sha(B/'PLAN.md'),'elapsed_seconds':time.monotonic()-START,
 'limitations':'Disposable CPU tensor reference steps, not training, CUDA optimizer equality, measured margin responses or historical learning causality.'}
with (B/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:result[k] for k in ('status','maps','candidate_rounding','map_cosines','counts','tiny_float64_max_error','elapsed_seconds')},indent=2))
