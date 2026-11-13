"""CPU-only error decomposition of two immutable recorded gradient tables."""
import hashlib,json,math,re,sys
from pathlib import Path
import numpy as np
import torch
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
OLD=ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
assert not torch.cuda.is_initialized()
torch.set_num_threads(1)
audit=read(OLD/'STOP_AUDIT.json')
assert all(sha(ROOT/p)==v for p,v in audit['artifacts_sha256'].items())
layout=read(OLD/'execution/seed42/environment.json')['layout']
result={}
for step in (0,16):
    folder=OLD/f'execution/seed42/EXACT_J/probe{step}'
    data=torch.load(folder/'gradients.pt',map_location='cpu',weights_only=False)
    G=data['G'];raw_saved=np.asarray(data['raw']);raw=np.asarray(raw_saved,dtype=np.float64);w=np.asarray(data['weights'],dtype=np.float64)
    assert G.shape==(8,1605632) and raw.shape==(1605632,) and w.shape==(8,)
    assert np.isfinite(G).all() and np.isfinite(raw).all() and np.isfinite(w).all()
    reconstructed=-(w@G.astype(np.float64));error=reconstructed-raw
    raw_norm=np.linalg.norm(raw);rec_norm=np.linalg.norm(reconstructed);err_norm=np.linalg.norm(error)
    rel=err_norm/raw_norm;cos=float(np.dot(raw,reconstructed)/(raw_norm*rec_norm))
    gate=read(folder/'gradient_gate.json')
    legacy_rel=float(np.linalg.norm(reconstructed-raw_saved)/np.linalg.norm(raw_saved))
    legacy_cos=float(np.dot(raw_saved,reconstructed)/(np.linalg.norm(raw_saved)*np.linalg.norm(reconstructed)))
    assert abs(legacy_rel-gate['relative_l2'])<1e-12 and abs(legacy_cos-gate['cosine'])<1e-12
    scale=float(np.dot(raw,reconstructed)/np.dot(reconstructed,reconstructed))
    perpendicular=raw-scale*reconstructed
    terms=[];off=0;groups={}
    for row in layout:
        n=row['numel'];sl=slice(off,off+n);off+=n
        en=float(np.dot(error[sl],error[sl]));rn=float(np.dot(raw[sl],raw[sl]))
        key=('A' if 'lora_A' in row['name'] else 'B')+'/'+('q_proj' if 'q_proj' in row['name'] else 'v_proj')
        g=groups.setdefault(key,{'error_squared':0.,'raw_squared':0.,'coordinates':0})
        g['error_squared']+=en;g['raw_squared']+=rn;g['coordinates']+=n
        terms.append({'name':row['name'],'numel':n,'error_energy_share':en/err_norm**2,
                      'relative_l2':math.sqrt(en/max(rn,1e-300)),'raw_energy':rn})
    assert off==1605632 and abs(sum(x['error_energy_share'] for x in terms)-1)<1e-12
    for v in groups.values():
        v['error_energy_share']=v['error_squared']/err_norm**2
        v['relative_l2']=math.sqrt(v['error_squared']/max(v['raw_squared'],1e-300))
    contribution_norms=[float(abs(w[i])*np.linalg.norm(G[i].astype(float))) for i in range(8)]
    sum_norms=sum(contribution_norms)
    float32_rec=-(w.astype(np.float32)@G)
    linear_fp32_error=float(np.linalg.norm(float32_rec.astype(float)-reconstructed)/raw_norm)
    changed=(np.signbit(raw)!=np.signbit(reconstructed))&(raw!=0)&(reconstructed!=0)
    result[str(step)]={'relative_l2':float(rel),'cosine':cos,'original_dtype_gate_relative_l2':legacy_rel,'original_dtype_gate_cosine':legacy_cos,'raw_norm':float(raw_norm),'reconstructed_norm':float(rec_norm),
        'error_norm':float(err_norm),'best_global_rescaling_of_reconstructed_to_raw':scale,
        'residual_relative_l2_after_best_rescaling':float(np.linalg.norm(perpendicular)/raw_norm),
        'sum_weighted_pair_norms':sum_norms,'cancellation_ratio_sum_norms_over_reconstructed_norm':sum_norms/rec_norm,
        'error_over_sum_weighted_pair_norms':float(err_norm/sum_norms),
        'float32_vs_float64_saved_linear_sum_relative_error':linear_fp32_error,
        'coordinate_sign_disagreements':int(changed.sum()),
        'raw_energy_fraction_on_sign_disagreements':float(np.dot(raw[changed],raw[changed])/raw_norm**2),
        'groups':groups,'parameters':sorted(terms,key=lambda x:-x['error_energy_share']),
        'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [folder/'gradients.pt',folder/'gradient_gate.json']}}
assert not torch.cuda.is_initialized()
output={'status':'PASS_CPU_SAVED_ARRAY_DECOMPOSITION','checkpoints':result,
 'model_loads':0,'model_forwards':0,'model_backwards':0,'optimizer_updates':0,'new_history_maps':0,
 'cuda_initialized':False,'original_gate_unchanged':True,'source_sha256':sha(Path(__file__)),
 'limitations':'No repeat backward, finite perturbation or precision contrast; cannot identify framework/kernel cause from saved aggregate mismatch alone.'}
with (BASE/'RESULTS.json').open('x') as f:json.dump(output,f,indent=2)
print(json.dumps({k:{n:v for n,v in r.items() if n not in ('parameters','input_sha256')} for k,r in result.items()},indent=2))
