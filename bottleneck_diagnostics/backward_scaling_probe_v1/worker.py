"""Prepared, unexecuted three-path measurement; 24 forwards, 17 backwards."""
import hashlib,importlib.metadata,json,os,time,traceback
from pathlib import Path
from .common import *
C={'model_load_attempts':0,'model_loads':0,'checkpoint_installs':0,'forward_attempts':0,'forwards':0,
   'backward_attempts':0,'backwards':0,'logit_derivatives':0,'input_tokens':0,'optimizer_creations':0,
   'optimizer_updates':0,'reward_calls':0,'paid_api_calls':0}
def event(name,**v):
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps({'event':name,'time':time.time(),'counts':dict(C),**v})+'\n')
def main():
    receipt=json.loads((OUT/'admission.json').read_text());authorize(receipt['approval_path'])
    assert digest(Path(receipt['approval_path']))==receipt['approval_sha256']
    assert digest(BASE/'MANIFEST.json')==receipt['manifest_sha256']
    dump(OUT/'worker_invocation.json',{'pid':os.getpid(),'manifest_sha256':receipt['manifest_sha256']})
    def budget(extra_bytes=0):
        assert time.monotonic()<receipt['deadline'],'Deadline'
        assert sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())+extra_bytes<512*1024**2,'Artifact cap'
    old=json.loads((ROOT/'bottleneck_diagnostics/resource_load_v1/PLAN.json').read_text())
    for x in old['files']:
        budget();p=Path(old['native_path'])/x['name'];assert p.stat().st_size==x['bytes'] and digest(p)==x['sha256']
    assert {p:importlib.metadata.version(p) for p in old['versions']}==old['versions']
    snapshot=host_snapshot();dump(OUT/'before_import_admission.json',snapshot);assert headroom_gib(snapshot)>=12
    assert os.environ.get('PYTORCH_ALLOC_CONF') is None
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
        HF_HUB_DISABLE_TELEMETRY='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TOKENIZERS_PARALLELISM='false')
    import random,numpy as np,torch
    import harness_rsi_4060_smoke as original
    from bottleneck_diagnostics.objectives import STATES,TARGETS,objective,analytic_gradient
    torch.set_num_threads(1);random.seed(42);np.random.seed(42);torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True);assert torch.cuda.is_available()
    dump(OUT/'environment.json',{'versions':old['versions'],'gpu':torch.cuda.get_device_name(0),
         'cuda_runtime':torch.version.cuda,'attention':'original SDPA, unchanged',
         'nondeterminism':'deterministic algorithms warn_only; no repeat or kernel replacement'})
    budget();C['model_load_attempts']+=1;event('model_load_started')
    model,tok=original.init_model(old['native_path'],8,None);C['model_loads']+=1
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for n,p in named]
    assert model.is_loaded_in_4bit and all(p.is_cuda for p in model.parameters())
    assert sum(p.numel() for p in params)==1605632
    checkpoint=ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/EXACT_J/probe16/before.pt'
    snap=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert [r['name'] for r in snap['layout']]==[n for n,p in named]
    with torch.no_grad():
        for p,x in zip(params,snap['weights']):assert list(p.shape)==list(x.shape);p.copy_(x.to(p.device))
    C['checkpoint_installs']+=1
    saved_rng=snap['rng'];del snap
    def phash():return hashlib.sha256(b''.join(p.detach().float().cpu().numpy().tobytes() for p in params)).hexdigest()
    original_hash=phash();assert original_hash=='267bac393839099c5323eb42d118582fe7313f833bb5279a4c6618c1d968408c'
    def restore():
        random.setstate(saved_rng['python']);np.random.set_state(saved_rng['numpy'])
        torch.set_rng_state(saved_rng['cpu']);torch.cuda.set_rng_state_all(saved_rng['cuda'])
    expected=json.loads((ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/EXACT_J/curve.jsonl').read_text().splitlines()[-1])
    expected=np.array([r['probabilities'] for r in expected['states']]).reshape(8,2)
    ids=original.action_ids(tok);assert ids==[15,16]
    pairs=[(s,j) for s in STATES for j in (0,1)];labels=[TARGETS[i//2][i%2] for i in range(8)]
    lengths=[int(tok.apply_chat_template([{'role':'user','content':original.prompt(s,j)}],tokenize=True,
         add_generation_prompt=True,enable_thinking=False,return_tensors='pt').shape[-1]) for s,j in pairs]
    assert sum(lengths)*3==1764
    def pre(m,a):
        budget();assert C['forward_attempts']<24;C['forward_attempts']+=1;event('forward_started')
    def post(m,a,o):C['forwards']+=1
    model.register_forward_pre_hook(pre);model.register_forward_hook(post)
    def forward(i):
        z=original.choice_logits(model,tok,*pairs[i],ids);C['input_tokens']+=lengths[i]
        p=z.detach().double().softmax(-1).cpu().numpy();assert np.max(np.abs(p-expected[i]))<=1e-5
        event('forward_completed',pair=i,probabilities=p.tolist());return z
    def backward(loss):
        budget();assert C['backward_attempts']<17;C['backward_attempts']+=1;event('backward_started')
        loss.backward();torch.cuda.synchronize();C['backwards']+=1;event('backward_completed')
    def flat():
        assert all(p.grad is not None for p in params)
        v=np.concatenate([p.grad.detach().float().cpu().numpy().reshape(-1) for p in params]);assert np.isfinite(v).all();return v
    def save(name,array):
        budget(array.nbytes+4096)
        with (OUT/name).open('xb') as f:np.save(f,array,allow_pickle=False)
    model.train();restore();model.zero_grad(set_to_none=True)
    z=torch.stack([forward(i) for i in range(8)]).reshape(4,2,2);loss=objective(z,'EXACT_J')
    upstream=torch.autograd.grad(loss,z,retain_graph=True)[0];C['logit_derivatives']+=1
    err=float((upstream-analytic_gradient(z,'EXACT_J')).abs().max());assert err<=5e-7
    upstream=upstream.detach().reshape(8,2)
    assert float(upstream.sum(-1).abs().max())<=5e-7
    w=torch.stack([-upstream[i,labels[i]] for i in range(8)]).detach();assert bool((w>0).all())
    backward(loss);A=flat();save('A.npy',A)
    assert phash()==original_hash;event('path_completed',path='A',parameter_hash=original_hash)
    del z,loss,upstream
    tables={}
    for path in ('B','C'):
        restore();table=np.empty((8,len(A)),dtype=np.float32)
        for i in range(8):
            model.zero_grad(set_to_none=True);zi=forward(i);margin=zi[labels[i]]-zi[1-labels[i]]
            backward(-w[i]*margin if path=='B' else margin)
            table[i]=flat();del zi,margin
        assert phash()==original_hash;save(path+'_rows.npy',table);tables[path]=table
        event('path_completed',path=path,parameter_hash=original_hash)
    ww=w.double().cpu().numpy();avec=A.astype(np.float64)
    b=tables['B'].sum(0,dtype=np.float64)
    c=-(ww@tables['C'].astype(np.float64))
    def compare(v,u):
        return {'absolute_l2':float(np.linalg.norm(v-u)),'relative_l2':float(np.linalg.norm(v-u)/max(np.linalg.norm(u),1e-30)),
                'cosine':float(np.dot(v,u)/max(np.linalg.norm(v)*np.linalg.norm(u),1e-30))}
    metrics={'B_vs_A':compare(b,avec),'C_vs_A':compare(c,avec),'B_vs_C':compare(b,c)}
    per_parameter=[];off=0
    for name,p in named:
        n=p.numel();sl=slice(off,off+n);off+=n
        per_parameter.append({'name':name,'shape':list(p.shape),'numel':n,'B_vs_A':compare(b[sl],avec[sl]),'C_vs_A':compare(c[sl],avec[sl])})
    model.zero_grad(set_to_none=True);assert phash()==original_hash
    assert C['forwards']==C['forward_attempts']==24 and C['backwards']==C['backward_attempts']==17 and C['input_tokens']==1764
    assert sum((OUT/n).stat().st_size for n in ('A.npy','B_rows.npy','C_rows.npy'))<=256*1024**2
    budget()
    dump(OUT/'result.json',{'status':'PASS_PATH_MEASUREMENT','counts':C,'metrics':metrics,'weights':ww.tolist(),
       'parameters':per_parameter,'parameter_hash_unchanged':True,'parameter_hash':original_hash,
       'actual_upstream_gradient_error':err,'backward_scaling_signal':metrics['B_vs_A']['relative_l2']<=.5*metrics['C_vs_A']['relative_l2'],
       'data_sha256':{n:digest(OUT/n) for n in ('A.npy','B_rows.npy','C_rows.npy')},
       'limitations':'One endpoint, no repetitions, original nondeterministic SDPA. Specific weighted contributions cannot be reused as an arbitrary-weight Jacobian.'})
    print('Completed path measurement; zero optimizer updates',flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        dump(OUT/'failure.json',{'traceback':traceback.format_exc(),'counts':C,'retry':False});raise
