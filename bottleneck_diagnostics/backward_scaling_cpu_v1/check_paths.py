"""Validate three reverse-mode paths on one tiny fixed CPU graph."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
assert not torch.cuda.is_initialized()
torch.set_num_threads(1)
from bottleneck_diagnostics.objectives import objective,TARGETS,analytic_gradient
counts={'tiny_forwards':0,'tiny_backwards':0,'logit_derivatives':0,'optimizer_updates':0,'Qwen_loads':0}
rng=torch.Generator().manual_seed(42)
X=torch.randn(8,12,generator=rng,dtype=torch.float64)*.7
W=torch.randn(12,6,generator=rng,dtype=torch.float64)*.2
V=torch.randn(6,2,generator=rng,dtype=torch.float64)*.2
labels=[t[j] for t in TARGETS for j in (0,1)]
results={}
for dtype in (torch.float64,torch.float32,torch.bfloat16):
    pdtype=torch.float64 if dtype==torch.float64 else torch.float32
    p=[W.to(pdtype).clone().requires_grad_(),V.to(pdtype).clone().requires_grad_()]
    def param_hash():return hashlib.sha256(b''.join(a.detach().numpy().tobytes() for a in p)).hexdigest()
    initial_hash=param_hash()
    def forward(i):
        counts['tiny_forwards']+=1;assert counts['tiny_forwards']<=72
        return (torch.tanh(X[i].to(dtype)@p[0].to(dtype))@p[1].to(dtype)).to(pdtype)
    def clear():
        for a in p:a.grad=None
    def backward(z):
        counts['tiny_backwards']+=1;assert counts['tiny_backwards']<=51;z.backward()
    def flat():return np.concatenate([a.grad.detach().double().numpy().reshape(-1) for a in p])
    z=torch.stack([forward(i) for i in range(8)]).reshape(4,2,2)
    loss=objective(z,'EXACT_J');g=torch.autograd.grad(loss,z,retain_graph=True)[0];counts['logit_derivatives']+=1
    derivative_error=float((g-analytic_gradient(z,'EXACT_J')).abs().max())
    assert derivative_error<=(1e-12 if dtype==torch.float64 else 5e-7)
    upstream=g.detach().reshape(8,2)
    w=[-upstream[i,labels[i]] for i in range(8)]
    assert all(float(v)>0 for v in w)
    expected=z.detach().reshape(8,2)
    backward(loss);A=flat();B=[];C=[]
    for i in range(8):
        clear();zi=forward(i);assert torch.equal(zi.detach(),expected[i])
        backward(-w[i]*(zi[labels[i]]-zi[1-labels[i]]));B.append(flat())
    for i in range(8):
        clear();zi=forward(i);assert torch.equal(zi.detach(),expected[i])
        backward(zi[labels[i]]-zi[1-labels[i]]);C.append(-float(w[i])*flat())
    b=np.stack(B).sum(0,dtype=np.float64);c=np.stack(C).sum(0,dtype=np.float64)
    denom=np.linalg.norm(A)
    metrics={n:{'absolute_l2':float(np.linalg.norm(v-A)),'relative_l2':float(np.linalg.norm(v-A)/denom),
                'cosine':float(np.dot(v,A)/(np.linalg.norm(v)*denom))} for n,v in [('B',b),('C',c)]}
    assert all(np.isfinite(v).all() for v in (A,b,c))
    if dtype==torch.float64:assert max(m['absolute_l2'] for m in metrics.values())<=1e-10
    assert param_hash()==initial_hash
    results[str(dtype)]={'paths':metrics,'raw_A_norm':float(denom),'B_C_absolute_l2':float(np.linalg.norm(b-c)),
                        'max_logit_derivative_error':derivative_error,'parameter_hash_unchanged':True}
assert counts['tiny_forwards']==72 and counts['tiny_backwards']==51 and counts['logit_derivatives']==3
assert not torch.cuda.is_initialized()
output={'status':'PASS_CPU_FIXTURE','results':results,'counts':counts,'cuda_initialized':False,
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'limitations':'One fixed tiny CPU graph, not Qwen/NF4/SDPA or an empirical gradient-variance experiment. Lower-precision discrepancies are measured, not required to show a chosen ordering.'}
with (BASE/'RESULTS.json').open('x') as f:json.dump(output,f,indent=2)
print(json.dumps(output,indent=2))
