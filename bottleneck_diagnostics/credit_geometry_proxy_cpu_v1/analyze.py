"""Finite-support credit moments under a fixed, explicitly proxy gradient map."""
import hashlib,itertools,json,math,sys,time
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
from harness_rsi_4060_smoke import reward as historical_reward,targets
START=time.monotonic()
INPUTS={
 'bottleneck_diagnostics/response_robustness_cpu_v1/RESULTS.json':'1b7ab57f1eb294b3d40c38f53151cfc2cfe84a45a895832e59a92f9d08eb0eb2',
 'bottleneck_diagnostics/backward_scaling_probe_v1/execution/events.jsonl':'fb9465b6eb2778bffce9e18cd5dc29d581b8564c4a8619e13ec861de520970b7',
 'harness_rsi_4060_smoke.py':'0af043c0fb9c0bc0b4380b96702f502b68bd59bd41f819cb692da03d31f28f98'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (BASE/'RESULTS.json').exists(),'Never overwrite an execution'
for name,expected in INPUTS.items():assert sha(ROOT/name)==expected,name
saved=json.loads((ROOT/list(INPUTS)[0]).read_text())
assert saved['status']=='PASS_SAVED_VECTOR_CERTIFICATES'
for name,expected in saved['input_sha256'].items():assert sha(ROOT/name)==expected,name
K=np.asarray(saved['gram'],dtype=np.float64)
assert K.shape==(8,8) and np.isfinite(K).all() and np.max(abs(K-K.T))<1e-10
assert np.linalg.eigvalsh(K).min()>0
events=[json.loads(s) for s in (ROOT/list(INPUTS)[1]).read_text().splitlines()]
forwards=[r for r in events if r['event']=='forward_completed'];assert len(forwards)==24
prob=np.array([r['probabilities'] for r in forwards[:8]]).reshape(4,2,2)
for ix in range(3):
    assert [r['pair'] for r in forwards[ix*8:(ix+1)*8]]==list(range(8))
    assert np.array_equal(prob,np.array([r['probabilities'] for r in forwards[ix*8:(ix+1)*8]]).reshape(4,2,2))
assert np.all(prob>0) and np.max(abs(prob.sum(-1)-1))<1e-12
states=list(itertools.product((0,1),repeat=2));actions=np.array(list(itertools.product((0,1),repeat=2)))
groups=np.array(list(itertools.product(range(4),repeat=4)))
choices=np.array(list(itertools.product((0,1),repeat=4)))
cost={'O':4,'F':12,'S':8,'P':8};records=[];covs={m:[] for m in cost};mus=[]
calls=0;estimates=0;max_mean_error=0.;max_conditional_error=0.;max_cov_error=0.
def cached_reward(s,a):
    global calls
    t=(s[0]^s[1],1-s[1])
    v=sum(.35 if x==y else -.35 for x,y in zip(a,t) if x is not None)
    v+=.25 if all(x is not None and x==y for x,y in zip(a,t)) else 0.
    original=historical_reward(s,tuple(a));calls+=2
    assert abs(v-original)<1e-14
    return v
def moments(samples,weights,mu):
    global estimates,max_mean_error
    assert np.isfinite(samples).all() and np.isfinite(weights).all()
    assert abs(weights.sum()-1)<1e-12 and weights.min()>=0
    mean=weights@samples;err=float(np.max(abs(mean-mu)));max_mean_error=max(max_mean_error,err)
    assert err<2e-12
    centered=samples-mean;cov=(centered*weights[:,None]).T@centered
    assert np.linalg.eigvalsh(cov).min()>-1e-12
    estimates+=len(weights)
    return mean,cov
for sn,(s,p) in enumerate(zip(states,prob)):
    t=np.array(targets(s));q=np.array([p[j,t[j]] for j in (0,1)])
    success=actions==t;scores=success.astype(float)-q
    r=np.array([cached_reward(s,a) for a in actions])
    cf=np.array([[cached_reward(s,[None,a[1]]),cached_reward(s,[a[0],None])] for a in actions])
    delta=r[:,None]-cf;h=scores*delta
    bp=np.prod(np.array([[p[j,a[j]] for j in (0,1)] for a in actions]),axis=1)
    gp=np.prod(bp[groups],axis=1)
    mu=q*(1-q)*(.7+.25*q[::-1]);mus.append(mu)
    assert np.max(abs(bp@h-mu))<1e-13
    rg=r[groups];sc=scores[groups];hg=h[groups]
    baseline=(rg.sum(1)[:,None]-rg)/3
    O=(sc*(rg-baseline)[:,:,None]).mean(1);F=hg.mean(1)
    sel=hg[:,None,:,:]*np.eye(2)[choices][None,:,:,:]
    S=(2*sel).sum(2)/4
    norms=np.sqrt(np.diag(K)[2*sn:2*sn+2])
    contribution_norm=abs(h)*norms
    rho=contribution_norm/contribution_norm.sum(1)[:,None]
    assert np.all(rho>0) and np.max(abs(rho.sum(1)-1))<1e-14
    inv=1/rho[groups]
    P=(sel*inv[:,None,:,:]).sum(2)/4
    chosen_rho=np.sum(rho[groups][:,None,:,:]*np.eye(2)[choices][None,:,:,:],axis=-1)
    conditional_weights=np.prod(chosen_rho,axis=2)
    for sample,ww in ((S,np.full((256,16),1/16)),(P,conditional_weights)):
        err=float(np.max(abs(np.einsum('gc,gci->gi',ww,sample)-F)))
        max_conditional_error=max(max_conditional_error,err);assert err<2e-13
    distributions={'O':(O,gp),'F':(F,gp),'S':(S.reshape(-1,2),np.repeat(gp/16,16)),
                   'P':(P.reshape(-1,2),(gp[:,None]*conditional_weights).reshape(-1))}
    local={}
    for method,(samples,weights) in distributions.items():
        mean,cov=moments(samples,weights,mu);covs[method].append(cov);local[method]=cov
        sub=K[2*sn:2*sn+2,2*sn:2*sn+2]
        records.append({'state':list(s),'method':method,'correct_probabilities':q.tolist(),
            'mean_correct_margin_coefficients':mean.tolist(),'coefficient_covariance':cov.tolist(),
            'logit_trace':float(np.trace(cov)),
            'saved_map_trace':float(np.trace(sub@cov)),
            'diagonal_map_trace':float(np.diag(sub)@np.diag(cov)),
            'parent_oracle_rho':rho.tolist() if method=='P' else None})
    parent_cov=(h-mu).T@((h-mu)*bp[:,None])/4
    err=float(np.max(abs(parent_cov-local['F'])));max_cov_error=max(max_cov_error,err);assert err<1e-13
    for method,rr in (('S',np.full((4,2),.5)),('P',rho)):
        extra=(np.diag(bp@(h*h/rr))-(h*bp[:,None]).T@h)/4
        err=float(np.max(abs(local[method]-local['F']-extra)));max_cov_error=max(max_cov_error,err)
        assert err<1e-13 and np.linalg.eigvalsh(extra).min()>-1e-13
    assert time.monotonic()-START<170
mus=np.asarray(mus);mean8=mus.reshape(-1)/4
means_by_state=np.zeros((4,8))
for sn in range(4):means_by_state[sn,2*sn:2*sn+2]=mus[sn]
state_center=means_by_state-mean8;state_cov=state_center.T@state_center/4
assert np.linalg.eigvalsh(state_cov).min()>-1e-12
metrics={'identity_logit':np.eye(8),'diagonal_saved_map':np.diag(np.diag(K)),'saved_shared_map':K}
aggregates=[]
for metric,M in metrics.items():
    state_var=float(np.trace(M@state_cov));signal=float(mean8@M@mean8)
    for method in cost:
        within=np.zeros((8,8))
        for sn in range(4):within[2*sn:2*sn+2,2*sn:2*sn+2]=covs[method][sn]/4
        conditional=float(np.trace(M@within));balanced=conditional/4;iid=conditional+state_var
        assert conditional>=0 and iid>=0
        aggregates.append({'metric':metric,'method':method,'conditional_trace_mean':conditional,
          'balanced_four_group_average_trace':balanced,'balanced_cycle_conditions':4*cost[method],
          'balanced_variance_times_conditions':balanced*4*cost[method],
          'state_selection_trace':state_var,'IID_state_trace':iid,
          'IID_variance_times_conditions':iid*cost[method],
          'uniform_state_mean_squared_norm':signal,
          'nominal_conditions_per_group':cost[method]})
assert calls==96 and estimates==34816
assert max(v.nbytes for v in (sel,S,P,K))<64*1024**2
assert 'torch' not in sys.modules and 'transformers' not in sys.modules
result={'status':'PASS_FIXED_LINEAR_MAP_PROXY','endpoint':'seed42 Exact-J theta16, not round3 endpoints',
 'probabilities':prob.tolist(),'per_state':records,'aggregates':aggregates,
 'checks':{'max_mean_error':max_mean_error,'max_conditional_sparse_mean_error':max_conditional_error,
           'max_covariance_identity_error':max_cov_error,'all_24_saved_probabilities_identical':True},
 'counts':{'states':4,'group_estimates':estimates,'CPU_toy_reward_calls':calls,
           'model_loads':0,'forwards':0,'backwards':0,'GPU_calls':0,'parameter_updates':0,'paid_API_calls':0},
 'elapsed_seconds':time.monotonic()-START,'input_sha256':INPUTS,
 'source_sha256':sha(Path(__file__)),'plan_sha256':sha(BASE/'PLAN.md'),
 'limitations':['Fixed saved-vector linear map only, not actual finite-precision parameter-gradient covariance.',
   'The measured 6.04% error for one weight vector is not a uniform error bound for stochastic coefficients.',
   'Parent-oracle probabilities require information not available for free; nominal P cost is optimistic.',
   'One endpoint, no seeds, learning, clipping, optimizer history, real Harness or transfer evidence.',
   'Variance trace depends on metric/parameterization. IID state design differs from historical balanced cycling.']}
with (BASE/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:result[k] for k in ('status','checks','counts','aggregates','elapsed_seconds')},indent=2))
