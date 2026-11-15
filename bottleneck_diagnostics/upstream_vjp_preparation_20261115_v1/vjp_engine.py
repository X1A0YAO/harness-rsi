"""Shared actual reverse-mode engine for REAL and tiny CPU integration."""
import time
from pathlib import Path
import numpy as np
from vjp_common import CAPS,dump,digest
from metrics import compare
def execute(ctx,out,deadline):
    import torch
    from bottleneck_diagnostics.objectives import objective,analytic_gradient,TARGETS
    out=Path(out);out.mkdir(exist_ok=False)
    counts={'pair_forward_attempts':0,'pair_forwards':0,'parameter_backward_attempts':0,'parameter_backwards':0,'logit_derivatives':0,
      'input_tokens':0,'updates':0,'optimizer_constructions':0,'generated_tokens':0,'reward_evaluations':0,'paid_API_calls':0}
    labels=[x for pair in TARGETS for x in pair];n=sum(p.numel() for p in ctx.parameters);initial=ctx.parameter_hash();expected_hash=initial
    # Conservative live work-array allowance, including hashes, flattening and sums.
    array_bound=64*n+65536
    if array_bound>CAPS['new_CPU_array_bytes']:raise RuntimeError('New CPU array envelope exceeds512MiB')
    saved_bytes=0;path_logits={};path_meta={};comparisons={}
    def guard():
        if time.monotonic()>=deadline:raise RuntimeError('Diagnostic deadline')
        ctx.guard()
    def event(name,**v):ctx.event({'event':name,'counts':dict(counts),**v})
    def save(name,a,gradient=False):
        nonlocal saved_bytes
        guard()
        if gradient and saved_bytes+a.nbytes+1024>CAPS['saved_gradient_bytes']:raise RuntimeError('Saved gradient256MiB cap')
        with (out/name).open('xb') as f:np.save(f,a,allow_pickle=False)
        if gradient:saved_bytes+=(out/name).stat().st_size
    def clear():
        for p in ctx.parameters:p.grad=None
    def flat():
        if any(p.grad is None for p in ctx.parameters):raise RuntimeError('Missing parameter gradient')
        a=np.concatenate([p.grad.detach().cpu().numpy().reshape(-1) for p in ctx.parameters])
        if not np.isfinite(a).all():raise RuntimeError('Nonfinite parameter gradient')
        return a
    def forward(i,path):
        guard()
        if counts['pair_forward_attempts']>=32:raise RuntimeError('32 pair-forward cap')
        counts['pair_forward_attempts']+=1;event('forward_started',path=path,pair=i)
        z=ctx.forward(i,path)
        if z.shape!=(2,) or z.dtype not in (torch.float32,torch.float64) or not bool(torch.isfinite(z).all()):raise RuntimeError('Two finite logits required')
        p=z.detach().double().softmax(-1).cpu().numpy()
        error=float(np.max(np.abs(p-ctx.expected_probabilities[i])))
        if error>1e-5:raise RuntimeError('Saved endpoint probability gate')
        counts['pair_forwards']+=1;counts['input_tokens']+=ctx.input_lengths[i]
        if counts['input_tokens']>2352:raise RuntimeError('2352 input-token cap')
        values=z.detach().cpu().numpy().copy();path_logits.setdefault(path,[]).append(values)
        event('forward_complete',path=path,pair=i,logits=values.tolist(),dtype=str(z.dtype),probabilities=p.tolist(),saved_probability_max_error=error)
        return z
    def backward(value,path,upstream=None):
        guard()
        if counts['parameter_backward_attempts']>=18:raise RuntimeError('18 parameter-backward cap')
        counts['parameter_backward_attempts']+=1;event('backward_started',path=path,explicit_upstream=upstream is not None)
        if upstream is None:value.backward()
        else:torch.autograd.backward(value,grad_tensors=upstream)
        ctx.synchronize(path);counts['parameter_backwards']+=1;event('backward_complete',path=path)
    def finish_path(path):
        h=ctx.parameter_hash()
        if h!=expected_hash:raise RuntimeError('Parameter values changed without authorization')
        path_meta[path]['parameter_hash_after']=h;path_meta[path]['RNG_after']=ctx.rng_hash();event('path_complete',path=path,parameter_hash=h)
    def joint(path,derive=False):
        ctx.restore();clear();path_meta[path]={'RNG_before':ctx.rng_hash(),'objective':'EXACT_J','reduction':'mean over4 states','loss_scale':1.0,'unscale':1.0}
        z=torch.stack([forward(i,path) for i in range(8)]).reshape(4,2,2);loss=objective(z,'EXACT_J');up=None
        path_meta[path].update(loss=float(loss.detach()),loss_dtype=str(loss.dtype))
        if derive:
            counts['logit_derivatives']+=1
            if counts['logit_derivatives']>1:raise RuntimeError('One logit-only derivative cap')
            up=torch.autograd.grad(loss,z,retain_graph=True)[0].detach().reshape(8,2)
            analytic=analytic_gradient(z,'EXACT_J').reshape(8,2);error=float((up-analytic).abs().max())
            if error>(1e-12 if ctx.cpu_fixture else 5e-7) or not bool(torch.isfinite(up).all()):raise RuntimeError('Logit derivative identity')
            path_meta[path]['analytic_upstream_max_error']=error;path_meta[path]['upstream_dtype']=str(up.dtype)
            save('A1_UPSTREAM_EXACT.npy',up.cpu().numpy())
            residual=up.sum(-1).cpu().numpy();save('A1_ANTISYMMETRY_RESIDUAL.npy',residual)
            path_meta[path]['upstream_sum_absmax']=float(np.max(np.abs(residual)));path_meta[path]['upstream_sum_relative_absmax']=float(np.max(np.abs(residual))/max(float(up.abs().max()),1e-30))
            event('upstream_saved',full_two_logit_upstream=up.cpu().tolist(),residual=residual.tolist(),dtype=str(up.dtype))
        backward(loss,path);a=flat();save(path+'_GRAD.npy',a,True);finish_path(path);return a,up
    try:
        guard();event('engine_started',kind=ctx.kind,parameter_hash=initial,CPU_array_bound_bytes=array_bound)
        A1,up=joint('A1',True);A2,_=joint('A2');comparisons['A2_vs_A1']=compare(A2,A1,ctx.layout,cpu_fp64=ctx.cpu_fixture);del A2
        if not comparisons['A2_vs_A1']['gate_pass']:
            outcome='STOP_REPEATABILITY_GATE';event('repeatability_stop',D_and_B_not_started=True)
        else:
            D=None
            for path in ('D','B'):
                ctx.restore();clear();path_meta[path]={'RNG_before':ctx.rng_hash(),'objective':'saved A1 local VJP' if path=='D' else 'target-weighted scalar margin',
                  'reduction':'sum of8 actual upstream contributions','loss_scale':1.0,'unscale':1.0}
                total=np.zeros(n,dtype=np.float64)
                for i in range(8):
                    clear();zi=forward(i,path)
                    if path=='D':backward(zi,path,up[i])
                    else:
                        w=-up[i,labels[i]];backward(-w*(zi[labels[i]]-zi[1-labels[i]]),path)
                    row=flat();save(f'{path}_ROW_{i:02d}.npy',row,True);total+=row
                save(path+'_SUM_FLOAT64.npy',total,True);finish_path(path)
                if path=='D':
                    D=total;comparisons['D_vs_A1']=compare(D,A1,ctx.layout,cpu_fp64=ctx.cpu_fixture)
                else:comparisons['B_vs_D']=compare(total,D,ctx.layout,cpu_fp64=ctx.cpu_fixture)
            outcome='MEASURED_ALL_PATHS'
        clear()
        if ctx.parameter_hash()!=initial:raise RuntimeError('Final parameter hash changed')
        expected_F=16 if outcome=='STOP_REPEATABILITY_GATE' else 32;expected_B=2 if expected_F==16 else 18
        if counts['pair_forwards']!=expected_F or counts['parameter_backwards']!=expected_B or counts['logit_derivatives']!=1:raise RuntimeError('Branch count conservation')
        if ctx.root_counts()['attempts']!=counts['pair_forward_attempts'] or ctx.root_counts()['completed']!=counts['pair_forwards']:raise RuntimeError('Independent root-hook counts')
        for path,values in path_logits.items():save(path+'_LOGITS.npy',np.stack(values))
        result={'status':'DONE_BOUNDED_PATH_MEASUREMENT','outcome':outcome,'kind':ctx.kind,'counts':counts,'comparisons':comparisons,'path_metadata':path_meta,
          'parameter_hash_unchanged':True,'parameter_hash':initial,'layout':ctx.layout,'root_counts':ctx.root_counts(),'tracked_CPU_array_bound_bytes':array_bound,
          'saved_gradient_bytes':saved_bytes,'all_requested_numeric_gates_pass':outcome=='MEASURED_ALL_PATHS' and all(v['gate_pass'] for v in comparisons.values()),
          'limitation':'One saved endpoint and one objective direction; not arbitrary Jacobian, optimizer update, task gain or training authorization'}
        dump(out/'result.json',result);return result
    except BaseException as exc:
        dump(out/'engine_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'counts':counts,'root_counts':ctx.root_counts(),'partial_paths':list(path_meta)});raise
