"""Float64 blockwise comparisons; no model loading or gradient construction."""
import math
import numpy as np
from vjp_common import GATES
def compare(candidate,reference,layout,cpu_fp64=False):
    if candidate.shape!=reference.shape or candidate.ndim!=1 or sum(x['numel'] for x in layout)!=len(reference):raise ValueError('Parameter layout shape')
    if not np.isfinite(candidate).all() or not np.isfinite(reference).all():raise ValueError('Nonfinite gradient')
    sums=np.zeros(4,dtype=np.float64);pieces=[];off=0;maxabs=0.;signs=0
    for row in layout:
        sl=slice(off,off+row['numel']);off+=row['numel'];x=candidate[sl].astype(np.float64);y=reference[sl].astype(np.float64);e=x-y
        ee=float(np.dot(e,e));yy=float(np.dot(y,y));xx=float(np.dot(x,x));xy=float(np.dot(x,y));sums+=ee,yy,xx,xy
        yn=math.sqrt(yy);en=math.sqrt(ee);relative=en/yn if yn else None
        pass_block=relative<=GATES['parameter_relative_l2'] if yn>=GATES['parameter_reference_norm_cutoff'] else en<=GATES['small_parameter_absolute_l2']
        disagreement=int(((np.signbit(x)!=np.signbit(y))&(x!=0)&(y!=0)).sum());signs+=disagreement;maxabs=max(maxabs,float(np.max(np.abs(e),initial=0.)))
        pieces.append({'name':row['name'],'numel':row['numel'],'shape':row['shape'],'reference_norm':yn,'error_norm':en,
          'relative_l2':relative,'sign_disagreements':disagreement,'parameter_gate_pass':bool(pass_block),'error_squared':ee})
    en,yn,xn=map(math.sqrt,sums[:3]);relative=en/yn if yn else None;cosine=max(-1.,min(1.,sums[3]/(yn*xn))) if yn and xn else None
    threshold=GATES['CPU_fp64_relative_l2'] if cpu_fp64 else GATES['relative_l2']
    passed=relative is not None and relative<=threshold and cosine is not None and cosine>=GATES['cosine'] and all(r['parameter_gate_pass'] for r in pieces)
    for p in pieces:p['error_energy_share']=p.pop('error_squared')/sums[0] if sums[0] else 0.
    return {'relative_l2':relative,'cosine':cosine,'absolute_l2':en,'reference_norm':yn,'candidate_norm':xn,'max_absolute_error':maxabs,
      'sign_disagreements':signs,'gate_pass':bool(passed),'global_relative_threshold':threshold,'parameters':pieces}
