"""Qualify response signs and measure state-gradient contrasts from saved arrays."""
import hashlib,json,math
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
OLD=ROOT/'bottleneck_diagnostics/backward_scaling_probe_v1/execution'
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
r=read(OLD/'result.json')
assert all(sha(OLD/n)==v for n,v in r['data_sha256'].items())
assert read(OLD/'summary.json')['status']=='PASS_DIAGNOSTIC'
A=np.load(OLD/'A.npy',mmap_mode='r',allow_pickle=False)
G=np.load(OLD/'C_rows.npy',mmap_mode='r',allow_pickle=False)
assert G.shape==(8,1605632) and A.shape==(1605632,)
w=np.array(r['weights'],dtype=np.float64)
K=np.zeros((8,8));actual=np.zeros(8);proxy=np.zeros(8)
error2=0.;a2=0.;proxy2=0.;sum_err_response=np.zeros(8)
for offset in range(0,len(A),65536):
    g=G[:,offset:offset+65536].astype(np.float64)
    a=-A[offset:offset+65536].astype(np.float64);d=w@g;error=a-d
    assert np.isfinite(g).all() and np.isfinite(a).all()
    assert g.nbytes+a.nbytes+d.nbytes+error.nbytes<256*1024**2
    K+=g@g.T;actual+=g@a;proxy+=g@d;sum_err_response+=g@error
    error2+=float(error@error);a2+=float(a@a);proxy2+=float(d@d)
assert np.allclose(actual-proxy,sum_err_response,rtol=1e-10,atol=1e-10)
assert np.allclose(proxy,K@w,rtol=1e-10,atol=1e-10)
norms=np.sqrt(np.diag(K));bounds=norms*math.sqrt(error2)
assert np.all(np.abs(actual-proxy)<=bounds+1e-10)
labels=['00/c0','00/c1','01/c0','01/c1','10/c0','10/c1','11/c0','11/c1']
responses=[]
for i,label in enumerate(labels):
    interval=[float(proxy[i]-bounds[i]),float(proxy[i]+bounds[i])]
    certificate='positive' if interval[0]>0 else 'negative' if interval[1]<0 else 'unresolved'
    sign='positive' if actual[i]>0 else 'negative' if actual[i]<0 else 'zero'
    assert certificate=='unresolved' or certificate==sign
    responses.append({'pair':label,'proxy_inner_product':float(proxy[i]),'joint_A_inner_product':float(actual[i]),
        'absolute_response_gap':float(abs(actual[i]-proxy[i])),'cauchy_bound':float(bounds[i]),
        'interval':interval,'certificate_from_proxy_only':certificate,'observed_A_inner_product_sign':sign,
        'proxy_cosine':float(proxy[i]/(norms[i]*math.sqrt(proxy2))),
        'joint_A_cosine':float(actual[i]/(norms[i]*math.sqrt(a2)))})
def spectrum(k):
    values=np.linalg.eigvalsh(k)[::-1]
    assert values[-1]>=-1e-10*max(abs(values[0]),1)
    values=np.maximum(values,0);fractions=values/values.sum()
    return {'eigenvalues':values.tolist(),'trace_fractions':fractions.tolist(),
       'top_two_trace_fraction':float(fractions[:2].sum()),
       'participation_rank':float(1/(fractions@fractions))}
cos=K/np.outer(norms,norms)
# g(correct margin) = (2*target-1)*g(action1-action0).
target=np.array([0,1,1,0,1,1,0,0]);signs=2*target-1
H=K*np.outer(signs,signs)
walsh=np.array([[1,1,1,1],[-1,-1,1,1],[-1,1,-1,1],[1,-1,-1,1]],dtype=float)/2
contrast={}
for j in (0,1):
    ix=[j,j+2,j+4,j+6];sub=H[np.ix_(ix,ix)]
    energies=np.diag(walsh@sub@walsh.T)
    assert np.min(energies)>=-1e-10 and abs(energies.sum()-np.trace(sub))<1e-8
    contrast[str(j)]={name:float(value/np.trace(sub)) for name,value in zip(('constant','x','y','xy'),energies)}
result={'status':'PASS_SAVED_VECTOR_CERTIFICATES','responses':responses,'gram':K.tolist(),
 'raw_spectrum':spectrum(K),'unit_row_spectrum':spectrum(cos),'state_contrast_energy_fractions':contrast,
 'endpoint':'seed42 theta16','model_loads':0,'optimizer_updates':0,'new_model_gradients':0,'new_history_maps':0,
 'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [OLD/'A.npy',OLD/'C_rows.npy',OLD/'result.json',OLD/'summary.json']},
 'source_sha256':sha(Path(__file__)),
 'limitations':'Certificates concern inner products of fixed saved vectors, not finite parameter changes, true directional derivatives, full model capacity or stochastic variance.'}
with (BASE/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:result[k] for k in ('status','responses','raw_spectrum','unit_row_spectrum','state_contrast_energy_fractions')},indent=2))
