"""Read-only mmap of saved gradients; independent tiny CPU fp64 VJP checks."""
import os,time,json,hashlib,resource,sys,traceback
from pathlib import Path
START=time.monotonic();B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x);guard()
    return h.hexdigest()
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def guard():
    if time.monotonic()-START>118 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>512*1024:raise RuntimeError('120s/512MiB cap')
def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CUDA must be hidden')
    import numpy as np
    saved=ROOT/'bottleneck_diagnostics/backward_scaling_probe_v1/execution';r=read(saved/'result.json')
    for name,h in r['data_sha256'].items():
        if sha(saved/name)!=h:raise RuntimeError('Saved array source changed')
    A=np.load(saved/'A.npy',mmap_mode='r',allow_pickle=False);b=np.load(saved/'B_rows.npy',mmap_mode='r',allow_pickle=False);c=np.load(saved/'C_rows.npy',mmap_mode='r',allow_pickle=False)
    if A.shape!=(1605632,):raise RuntimeError('Shape')
    if b.shape!=(8,1605632) or c.shape!=(8,1605632):raise RuntimeError('Rows')
    layout=read(ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/environment.json')['layout']
    if [(x['name'],x['numel'],x.get('shape')) for x in layout]!=[(x['name'],x['numel'],x.get('shape')) for x in r['parameters']]:raise RuntimeError('Parameter order/shape mismatch')
    w=np.asarray(r['weights'],dtype=np.float64)
    if not np.array_equal(w,w.astype(np.float32).astype(np.float64)):raise RuntimeError('Not actual recorded float32 weights')
    pieces=[];off=0;aggregate={k:[0.,0.,0.,0.] for k in ('B','C')}
    for row in layout:
        n=row['numel'];sl=slice(off,off+n);off+=n;guard();a=A[sl].astype(np.float64);bb=b[:,sl].sum(0,dtype=np.float64);cc=-(w@c[:,sl].astype(np.float64))
        if not all(np.isfinite(x).all() for x in (a,bb,cc)):raise RuntimeError('Nonfinite saved array')
        item={'name':row['name'],'numel':n,'shape':row.get('shape'),'offset':off-n}
        for k,v in [('B',bb),('C',cc)]:
            en=float(np.dot(v-a,v-a));an=float(np.dot(a,a));vn=float(np.dot(v,v));dot=float(np.dot(v,a))
            item[k+'_relative_l2']=float(np.sqrt(en/max(an,1e-300)))
            aggregate[k]=[x+y for x,y in zip(aggregate[k],(en,an,vn,dot))]
        pieces.append(item)
    if off!=len(A):raise RuntimeError('Layout conservation')
    metrics={k:{'relative_l2':float(np.sqrt(v[0]/v[1])),'cosine':v[3]/float(np.sqrt(v[1]*v[2]))} for k,v in aggregate.items()}
    for k in ('B','C'):
        if abs(metrics[k]['relative_l2']-r['metrics'][k+'_vs_A']['relative_l2'])>1e-12:raise RuntimeError('Saved metric disagreement')
    rng=np.random.default_rng(42);X=rng.normal(size=(8,5));W=rng.normal(size=(5,3))*.2;V=rng.normal(size=(3,2))*.2;up=rng.normal(size=(8,2));H=np.tanh(X@W)
    def vjp(u):
        dV=H.T@u;dW=X.T@((u@V.T)*(1-H*H));return np.r_[dW.ravel(),dV.ravel()]
    g=vjp(up);parts=[]
    for i in range(8):
        u=np.zeros((8,2));u[i]=up[i];parts.append(vjp(u))
    tests={}
    for name,value in [('sum_of_rows',np.sum(parts,axis=0)),('mean_reduction',vjp(up/8)),('loss_scale_unscale',vjp(up*1024)/1024)]:
        target=g/8 if name=='mean_reduction' else g;relative=float(np.linalg.norm(value-target)/np.linalg.norm(target));tests[name]=relative
        if relative>1e-8:raise RuntimeError('fp64 synthetic VJP gate '+name)
    theta=np.r_[W.ravel(),V.ravel()];fd=np.empty_like(theta);eps=1e-5
    def loss(p):return float(np.sum((np.tanh(X@p[:15].reshape(5,3))@p[15:].reshape(3,2))*up))
    for i in range(len(theta)):
        plus=theta.copy();minus=theta.copy();plus[i]+=eps;minus[i]-=eps;fd[i]=(loss(plus)-loss(minus))/(2*eps);guard()
    tests['finite_difference_relative_l2']=float(np.linalg.norm(fd-g)/np.linalg.norm(g))
    if tests['finite_difference_relative_l2']>1e-8:raise RuntimeError('Independent finite difference gate')
    wrong_order=np.r_[g[15:],g[:15]];tests['reordered_parameter_vector_relative_error']=float(np.linalg.norm(wrong_order-g)/np.linalg.norm(g))
    if tests['reordered_parameter_vector_relative_error']<=1e-8:raise RuntimeError('Permutation negative control failed')
    result={'status':'PASS_CPU_MATH_AND_SAVED_ARRAY_AUDIT_NOT_NF4_REPAIR','saved_metrics':metrics,'synthetic_fp64_checks':tests,
      'parameters':pieces,'actual_upstream_weights_float32':w.tolist(),'saved_array_dtypes':{'A':str(A.dtype),'B':str(b.dtype),'C':str(c.dtype)},
      'source_sha256':{str((saved/n).relative_to(ROOT)):sha(saved/n) for n in r['data_sha256']},
      'missing_data':['Complete two-logit upstream tensor from path A was not saved; exact antisymmetry residual unavailable','No repeated NF4 backward or kernel contrast'],
      'original_joint_loss_reduction':'negative exact expected reward averaged over four states; margin contributions use actual float32 weights',
      'loss_scaling_original':'No GradScaler in pinned original worker; no posthoc claim of hidden scaling',
      'model_loads':0,'GPU_forwards':0,'GPU_backwards':0,'updates':0,'paid_API_calls':0,'CPU_synthetic_scalar_loss_evaluations':2*len(theta),
      'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'original_failures_unchanged':True}
    guard();dump(B/'RESULTS.json',result);print({k:v for k,v in result.items() if k not in ('parameters','source_sha256')},flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:dump(B/'FAILURE.json',{'status':'STOP_CPU_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc()});raise
