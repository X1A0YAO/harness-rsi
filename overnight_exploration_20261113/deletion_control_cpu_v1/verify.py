"""Read saved arrays and bound a fixed zero-mean deletion control. No training."""
import datetime,hashlib,json,math,os,resource,socket,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent.parent;P=B.parent/'residual_credit_cpu_v1';START=time.monotonic()
Q=(0.,.125,.25,.5,1.);H=(1,4,16,64,256);CONTROLS=[];BRANCHES=0
FAMILIES={'factual':('Outcome_factual','R_factual',0),'rloo':('O','R_rloo',0),'state':('Outcome_state','R_state',16)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,value):
    raw=json.dumps(value,indent=2,allow_nan=False)
    if sum(p.stat().st_size for p in B.rglob('*') if p.is_file())+len(raw.encode())>=8*1024**2:raise RuntimeError('Artifact cap')
    with (B/name).open('x') as f:f.write(raw);f.flush();os.fsync(f.fileno())
def check(name,value):
    if not bool(value):raise AssertionError(name)
    CONTROLS.append(name)
def deny(*a,**k):raise RuntimeError('No network/ML/weight read in saved oracle bound')
socket.socket.connect=deny;socket.create_connection=deny;socket.getaddrinfo=deny
def audit(event,args):
    if event=='import' and args[0].split('.')[0] in ('torch','transformers','tokenizers','peft','bitsandbytes'):deny()
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.pt','.pth','.safetensors','.bin')):deny()
sys.addaudithook(audit);resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
def guard():
    if time.monotonic()-START>=58:raise RuntimeError('CPU deadline')
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>256*1024:raise RuntimeError('CPU RSS cap')

def main():
    global BRANCHES
    check('before_cutoff',datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc))
    check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    prepared=json.loads((B/'PREPARED.json').read_text())
    for p,h in prepared['source_sha256'].items():check('source_'+p,sha(ROOT/p)==h)
    dump('ATTEMPT.json',{'one_attempt':True,'pid':os.getpid(),'model_tokenizer_reward_training_API':0})
    import numpy as np
    check('numpy_version',np.__version__==prepared['numpy_version'])
    old=json.loads((P/'RESULTS.json').read_text());records=[];max_z=max_mean=max_cov=0.
    with np.load(P/'DISTRIBUTIONS.npz',allow_pickle=False) as data:
        for row in old['per_state']:
            prefix='c'+str(row['case']).zfill(2);wg=data[prefix+'_wg'];ws=data[prefix+'_ws'];full=data[prefix+'_g_F']
            check('saved_weight_identity',np.max(abs(ws.reshape(256,16).sum(1)-wg))<1e-14)
            mu=np.array(row['oracle'])
            for family,(cheap,resid,setup) in FAMILIES.items():
                guard();y=data[prefix+'_g_'+cheap];r=data[prefix+'_g_'+resid];yr=np.repeat(y,16,axis=0);z=r-yr
                ey=wg@y;ez=ws@z;cy=y-ey;cyrep=yr-ey
                covy=(cy*wg[:,None]).T@cy;cross=(cyrep*ws[:,None]).T@z;lmat=(z*ws[:,None]).T@z
                v0=float(np.trace(covy));k=float(np.trace(cross));ell=float(np.trace(lmat))
                max_z=max(max_z,float(np.max(abs(ez))))
                check('both_target_same',np.max(abs(ey-mu))<1e-12 and np.max(abs(ws@r-mu))<1e-12)
                check('correction_mean_zero',np.max(abs(ez))<1e-12)
                check('positive_correction_second_moment',ell>0)
                check('Cauchy_bound',k*k<=v0*ell+1e-12)
                check('original_unit_variance_identity',abs(row['metrics'][resid]['raw']['trace']-(v0+2*k+ell))<1e-12)
                check('Full_conditional_reference',np.max(abs(r.reshape(256,16,2).mean(1)-full))<1e-12)
                gain=k*k/ell;grid=[];checks=[]
                for q in Q:
                    if q==0:
                        grid.append({'q':0.,'unit_coefficient':'UNDEFINED_AT_ZERO_QUERY','oracle_lambda':0.,'bounded_lambda':0.,'oracle_variance':v0,'bounded_variance':v0});continue
                    lam=-q*k/ell;bounded=float(np.clip(lam,0,1))
                    grid.append({'q':q,'unit_coefficient':1.,'oracle_lambda':lam,'bounded_lambda':bounded,
                      'unit_variance':v0+2*k+ell/q,'oracle_variance':v0-q*gain,
                      'bounded_variance':v0+2*bounded*k+bounded*bounded*ell/q})
                    check('oracle_minimum_and_nonnegative',v0-q*gain>=-1e-12 and v0-q*gain<=v0+1e-12)
                for q in (.5,1.):
                    for lam in (0.,1.,-q*k/ell):
                        values=np.concatenate((y,yr+lam*z/q),axis=0);weights=np.concatenate(((1-q)*wg,q*ws))
                        BRANCHES+=len(values);check('branch_cap',BRANCHES<=2193408)
                        mean=weights@values;center=values-mean;cov=(center*weights[:,None]).T@center
                        formula=covy+lam*(cross+cross.T)+lam*lam*lmat/q
                        me=float(np.max(abs(mean-mu)));ce=float(np.max(abs(cov-formula)))
                        max_mean=max(max_mean,me);max_cov=max(max_cov,ce)
                        check('direct_mixture_mean',me<1e-12);check('direct_mixture_covariance',ce<1e-12)
                        checks.append({'q':q,'lambda':lam,'mean':mean.tolist(),'covariance':cov.tolist(),'formula_covariance_error':ce})
                records.append({'policy':row['policy'],'state':row['state'],'case':row['case'],'family':family,
                  'cheap_method':cheap,'residual_method':resid,'setup_conditions':setup,'V0':v0,'K':k,'L':ell,'D':gain,
                  'mean_Y':ey.tolist(),'mean_Z':ez.tolist(),'CovY':covy.tolist(),'CovYZ':cross.tolist(),'EZZ':lmat.tolist(),
                  'lambda_star_q1':-k/ell,'grid':grid,'direct_mixture_checks':checks})
    check('84_saved_family_records',len(records)==84);check('2193408_branches',BRANCHES==2193408)
    aggregates=[]
    for parent in old['aggregates']:
        for family,(cheap,resid,setup) in FAMILIES.items():
            group=[x for x in records if x['policy']==parent['policy'] and x['family']==family];check('four_states',len(group)==4)
            v0=sum(x['V0'] for x in group)/4;k=sum(x['K'] for x in group)/4;ell=sum(x['L'] for x in group)/4
            dglobal=k*k/ell;dstate=sum(x['D'] for x in group)/4
            check('state_oracle_at_least_global',dstate>=dglobal-1e-12)
            panels=[]
            for horizon in H:
                c0=4+setup/horizon
                for mode,d in (('global_coefficient',dglobal),('state_specific_coefficients',dstate)):
                    for kind,extra in (('conditional_state_average',0.),('IID_state_8D',parent['IID_state_selection_trace_8D'])):
                        base=v0+extra;no_query=c0*base;query=(c0+4)*(base-d);curve=[]
                        for q in Q:
                            if q==0:bvar=base
                            elif mode=='global_coefficient':
                                lb=float(np.clip(-q*k/ell,0,1));bvar=base+2*lb*k+lb*lb*ell/q
                            else:bvar=extra+sum(x['V0']+2*float(np.clip(-q*x['K']/x['L'],0,1))*x['K']+float(np.clip(-q*x['K']/x['L'],0,1))**2*x['L']/q for x in group)/4
                            value=(c0+4*q)*(base-q*d)
                            check('unconstrained_endpoint_bound',value>=min(no_query,query)-1e-12)
                            curve.append({'q':q,'expected_conditions':c0+4*q,'oracle_variance':base-q*d,
                              'oracle_cost_product':value,'relative_to_no_query':value/no_query,
                              'bounded_variance':bvar,'bounded_cost_product':(c0+4*q)*bvar})
                        panels.append({'horizon':horizon,'coefficient_mode':mode,'variance_panel':kind,'C0':c0,'C1':4.,
                          'base_variance':base,'oracle_gain_D':d,'no_query_product':no_query,'always_query_oracle_product':query,
                          'always_query_better_with_free_oracle':query<no_query-1e-12,
                          'maximum_additional_cost_if_query_all':c0*base/(base-d)-(c0+4) if base>d else None,
                          'curve':curve})
            aggregates.append({'policy':parent['policy'],'family':family,'setup_conditions':setup,
              'mean_V0':v0,'mean_K':k,'mean_L':ell,'global_gain_D':dglobal,'state_oracle_gain_D':dstate,
              'lambda_star_global_q1':-k/ell,'lambda_star_state_q1':[x['lambda_star_q1'] for x in group],
              'IID_state_trace':parent['IID_state_selection_trace_8D'],'panels':panels})
    # A scalar analytic fixture disproves extension to lambda constrained in[0,1].
    qc=math.sqrt(4/5);pc=(1+qc)*(.2+.16/qc);p1=2*(.2+.16)
    check('bounded_counterexample_interior',0<qc<1 and pc<p1-1e-12 and p1<1)
    fixture={'V0':1.,'K':-.4,'L':.16,'C0':1.,'C1':1.,'coefficient_constraint':[0,1],
      'lambda':1.,'interior_q':qc,'interior_product':pc,'q1_product':p1,'q0_product':1.,
      'interpretation':'Analytic non-policy counterfixture; not a task/model measurement.'}
    for p,h in prepared['source_sha256'].items():check('unchanged_'+p,sha(ROOT/p)==h)
    check('no_ML_import',not any(k in sys.modules for k in ('torch','transformers','tokenizers','peft')));guard()
    result={'status':'PASS_SAVED_DELETION_CONTROL_ORACLE_BOUND_NOT_LEARNING','records':records,'aggregates':aggregates,
      'bounded_coefficient_counterfixture':fixture,'record_count':84,'aggregated_policy_families':21,'direct_branch_vectors':BRANCHES,
      'controls':len(CONTROLS),'control_names':CONTROLS,'max_mean_Z':max_z,'max_direct_mean_error':max_mean,
      'max_direct_covariance_error':max_cov,'source_sha256':prepared['source_sha256'],'numpy_version':np.__version__,
      'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      'new_policy_reward_Executor_model_tokenizer_GPU_backward_update_paid_API_calls':0,'retries':0,
      'oracle_calibration_cost':'Excluded/unmeasured. All coefficient gains are optimistic bounds, not deployable results.'}
    dump('RESULTS.json',result)
    print(json.dumps({k:result[k] for k in ('status','record_count','controls','direct_branch_vectors','max_direct_mean_error','max_direct_covariance_error','elapsed_seconds','peak_RSS_KiB')}),flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:dump('FAILURE.json',{'status':'STOP_NO_RETRY','error':repr(exc),'controls_passed':CONTROLS,'branches':BRANCHES});raise
