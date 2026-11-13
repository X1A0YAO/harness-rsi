"""Complete finite residual-credit distributions. No neural model or training."""
import datetime,hashlib,itertools,json,math,os,resource,socket,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent.parent;START=time.monotonic();G=4
CONTROLS=[];MAX_BIAS=0.;MAX_OLD=0.;MAX_CONDITIONAL=0.;MAX_COV=0.;OUTCOMES=0
CLIPS=(.05,.1,1.0);HORIZONS=(1,4,16,64,256)
COST={'O':4,'F':12,'S':8,'Outcome_factual':4,'Outcome_state':4,'R_zero':8,
 'R_oracle_half':12,'R_oracle_one':12,'R_oracle_over':12,'R_oracle_negative':12,
 'R_factual':8,'R_rloo':8,'R_state':8}
SETUP={m:16 if m in ('Outcome_state','R_state') else 0 for m in COST}
ALPHA={'R_oracle_half':.5,'R_oracle_one':1.,'R_oracle_over':1.5,'R_oracle_negative':-1.}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,x):
    raw=json.dumps(x,indent=2,allow_nan=False)
    if sum(p.stat().st_size for p in B.rglob('*') if p.is_file())+len(raw.encode())>=32*1024**2:raise RuntimeError('Artifact cap')
    with (B/name).open('x') as f:f.write(raw);f.flush();os.fsync(f.fileno())
def check(name,value):
    if not bool(value):raise AssertionError(name)
    CONTROLS.append(name)
def deadline():
    if time.monotonic()-START>=118:raise RuntimeError('CPU deadline')
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>512*1024:raise RuntimeError('CPU RSS cap')
def deny(*args,**kwargs):raise RuntimeError('No network/heavy ML/weights in offline residual gate')
socket.socket.connect=deny;socket.create_connection=deny;socket.getaddrinfo=deny
def audit(event,args):
    if event=='import' and args[0].split('.')[0] in ('torch','transformers','tokenizers','peft','bitsandbytes'):deny()
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):deny()
sys.addaudithook(audit);resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))

def main():
    global MAX_BIAS,MAX_OLD,MAX_CONDITIONAL,MAX_COV,OUTCOMES
    check('before_cutoff',datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc))
    check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    prepared=json.loads((B/'PREPARED.json').read_text())
    for p,h in prepared['source_sha256'].items():check('source_'+p,sha(ROOT/p)==h)
    dump('ATTEMPT.json',{'one_attempt':True,'pid':os.getpid(),'model_tokenizer_training':0})
    import numpy as np
    check('numpy_version',np.__version__==prepared['numpy_version'])
    sys.path.insert(0,str(ROOT));from harness_rsi_4060_smoke import reward,targets
    points=json.loads((ROOT/'round3_credit_assignment/policy_points.json').read_text())
    old=json.loads((ROOT/'round3_credit_assignment/gradient_exact.json').read_text())
    states=list(itertools.product((0,1),repeat=2));actions=np.array(states,dtype=np.int64)
    groups=np.array(list(itertools.product(range(4),repeat=4)),dtype=np.int64)
    choices=np.array(list(itertools.product((0,1),repeat=4)),dtype=np.int64);masks=np.eye(2,dtype=np.float64)[choices]
    reward_cache={}
    def r(s,a):
        key=(tuple(s),tuple(a))
        if key not in reward_cache:reward_cache[key]=reward(tuple(s),tuple(a))
        return reward_cache[key]
    rewards=[];deltas=[];baselines=[];setup_rows=[]
    for si,s in enumerate(states):
        facts=np.array([r(s,a) for a in states],dtype=np.float64);deleted=np.zeros((4,2))
        for ai,a in enumerate(states):
            for j in (0,1):
                v=list(a);v[j]=None;deleted[ai,j]=r(s,v)
        rewards.append(facts);deltas.append(facts[:,None]-deleted)
        ref=np.asarray(points['policies']['initial'][si],dtype=np.float64);b=[]
        for j in (0,1):
            value=0.
            for other in (0,1):
                a=[None,None];a[1-j]=other;label=r(s,a);value+=ref[1-j,other]*label
                setup_rows.append({'state':list(s),'component':j,'other_action':other,'deletion_return':label,'reference_weight':float(ref[1-j,other])})
            b.append(value)
        baselines.append(np.array(b))
    check('unique_toy_reward_calls32',len(reward_cache)==32)
    check('charged_setup_labels16',len(setup_rows)==16)
    dump('REFERENCE_BASELINES.json',{'reference_policy':'initial','state_baselines':[b.tolist() for b in baselines],
      'labels':setup_rows,'hypothetical_cold_setup_conditions':16,'actual_new_executor_calls':0})
    arrays={};rows=[];aggregates=[]
    def moments(v,w,true):
        check('probability_mass',abs(float(w.sum())-1)<1e-12)
        mean=w@v;center=v-mean;cov=(center*w[:,None]).T@center
        check('finite_moments',np.isfinite(mean).all() and np.isfinite(cov).all())
        check('covariance_psd',np.linalg.eigvalsh(cov).min()>=-1e-12)
        norm=np.linalg.norm(v,axis=1);tn=float(np.linalg.norm(true))
        cos=np.divide(v@true,norm*tn,out=np.zeros(len(v)),where=norm*tn>1e-14)
        mn=float(np.linalg.norm(mean))
        return {'mean':mean.tolist(),'covariance':cov.tolist(),'trace':float(np.trace(cov)),
          'squared_bias':float(np.square(mean-true).sum()),'mean_sample_cosine':float(w@cos),
          'cosine_of_mean':float(mean@true/(mn*tn)) if mn*tn>1e-14 else 0.,
          'mean_norm_over_target':mn/tn,'zero_probability':float(w[norm<=1e-14].sum())}
    case_id=0
    for name,policy in points['policies'].items():
        local=[]
        for si,(s,p) in enumerate(zip(states,policy)):
            deadline();p=np.asarray(p,dtype=np.float64);check('probability_table',p.shape==(2,2) and (p>0).all() and np.max(abs(p.sum(1)-1))<1e-12)
            t=targets(s);q=np.array([p[j,t[j]] for j in (0,1)])
            true=np.array([(2*t[j]-1)*q[j]*(1-q[j])*(.7+.25*q[1-j]) for j in (0,1)])
            bp=np.array([p[0,a]*p[1,b] for a,b in states]);wg=np.prod(bp[groups],axis=1);ws=np.repeat(wg/16,16)
            a=actions[groups];scores=a-p[:,1];facts=rewards[si][groups];delta=deltas[si][groups]
            h=scores*delta;full=h.mean(1);sparse=(2/G*np.einsum('lcj,gcj->glj',masks,h)).reshape(-1,2)
            adv=facts-(facts.sum(1)[:,None]-facts)/(G-1)
            estimates={'O':(scores*adv[:,:,None]).mean(1),'F':full,'S':sparse,
              'Outcome_factual':(scores*facts[:,:,None]).mean(1),
              'Outcome_state':(scores*(facts[:,:,None]-baselines[si])).mean(1)}
            # Cheap predictor branches use only facts/other factual rewards and
            # the frozen setup table. Full deltas enter only oracle controls and
            # the enumerated selected residual correction, never cheap predictions.
            pred={'R_zero':np.zeros(scores.shape),'R_factual':np.broadcast_to(facts[:,:,None],scores.shape),
              'R_rloo':np.broadcast_to(adv[:,:,None],scores.shape),
              'R_state':facts[:,:,None]-baselines[si]}
            for method,alpha in ALPHA.items():pred[method]=alpha*delta
            prediction_sha={m:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for m,v in pred.items()}
            extras={}
            for method,value in pred.items():
                tilde=scores*value;residual=h-tilde
                g=tilde.mean(1)[:,None,:]+2/G*np.einsum('lcj,gcj->glj',masks,residual)
                err=float(np.max(abs(g.mean(1)-full)));MAX_CONDITIONAL=max(MAX_CONDITIONAL,err)
                check(method+'_conditional_Full',err<1e-12)
                signed=residual.copy();signed[:,:,1]*=-1
                extras[method]=np.einsum('g,gci,gcj->ij',wg,signed,signed)/(G*G)
                estimates[method]=g.reshape(-1,2)
            check('zero_is_Sparse_pointwise',np.max(abs(estimates['R_zero']-sparse))<1e-14)
            check('oracle_one_is_Full_pointwise',np.max(abs(estimates['R_oracle_one']-np.repeat(full,16,axis=0)))<1e-14)
            prefix='c'+str(case_id).zfill(2);arrays[prefix+'_wg']=wg;arrays[prefix+'_ws']=ws
            metrics={};covs={}
            for method in COST:
                v=estimates[method];w=wg if len(v)==256 else ws;OUTCOMES+=len(v)
                check('weighted_outcome_cap',OUTCOMES<=1060864)
                raw=moments(v,w,true);err=float(np.max(abs(np.array(raw['mean'])-true)));MAX_BIAS=max(MAX_BIAS,err)
                check(method+'_analytic_mean',err<1e-12);covs[method]=np.array(raw['covariance'])
                if method in ('O','F','S'):
                    archived=next(x for x in old['per_state'] if x['policy']==name and x['state']==list(s) and x['method']==method)
                    err=float(np.max(abs(covs[method]-np.array(archived['covariance']))));MAX_OLD=max(MAX_OLD,err)
                    check(method+'_archive_covariance',err<1e-12)
                clips={};norm=np.linalg.norm(v,axis=1)
                for cap in CLIPS:
                    clipped=v*np.minimum(1,cap/np.maximum(norm,1e-300))[:,None]
                    cm=moments(clipped,w,true);cm['probability_clipped']=float(w[norm>cap].sum());clips[str(cap)]=cm
                metrics[method]={'raw':raw,'logit_radial_clip':clips,'nominal_conditions_per_group':COST[method],
                  'setup_conditions':SETUP[method],'oracle_full_deletion_information':method in ALPHA}
                arrays[prefix+'_g_'+method]=v
            for method,extra in extras.items():
                err=float(np.max(abs(covs[method]-covs['F']-extra)));MAX_COV=max(MAX_COV,err)
                check(method+'_covariance_decomposition',err<1e-12 and np.linalg.eigvalsh(extra).min()>-1e-12)
                if method in ALPHA:check(method+'_oracle_error_scaling',np.max(abs(extra-(1-ALPHA[method])**2*extras['R_zero']))<1e-12)
            row={'case':case_id,'policy':name,'state':list(s),'probabilities':p.tolist(),'oracle':true.tolist(),
              'prediction_sha256_before_selection':prediction_sha,'metrics':metrics,
              'selection_covariance':{m:v.tolist() for m,v in extras.items()},'group_count':256,'selection_count_per_group':16}
            rows.append(row);local.append(row);case_id+=1
        mu=np.array([x['oracle'] for x in local]);mu8=mu.ravel()/4
        state_trace=float(np.square(mu).sum(1).mean()-np.square(mu8).sum())
        panel={'policy':name,'IID_state_selection_trace_8D':state_trace,'methods':{}}
        for method in COST:
            within=sum(x['metrics'][method]['raw']['trace'] for x in local)/4
            panel['methods'][method]={'within_state_trace':within,'IID_state_total_trace_8D':within+state_trace,
              'cost':COST[method],'setup':SETUP[method],
              'amortized':{str(n):{'conditions_per_group':COST[method]+SETUP[method]/n,
                'within_variance_times_cost':within*(COST[method]+SETUP[method]/n),
                'IID_variance_times_cost':(within+state_trace)*(COST[method]+SETUP[method]/n)} for n in HORIZONS}}
        aggregates.append(panel)
    check('28_policy_states',len(rows)==28);check('1060864_weighted_outcomes',OUTCOMES==1060864)
    check('32_toy_reward_calls_total',len(reward_cache)==32)
    check('no_heavy_ML_imports',not any(k in sys.modules for k in ('torch','transformers','tokenizers','peft')))
    for p,h in prepared['source_sha256'].items():check('unchanged_'+p,sha(ROOT/p)==h)
    deadline()
    with (B/'DISTRIBUTIONS.npz').open('xb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    result={'status':'PASS_COMPLETE_FINITE_RESIDUAL_GATE_NOT_LEARNING','per_state':rows,'aggregates':aggregates,
      'policy_points':7,'state_policy_points':28,'action_groups':7168,'selection_configs_per_residual_method':114688,
      'weighted_outcome_vectors':OUTCOMES,'method_count':len(COST),'clips':list(CLIPS),'horizons':list(HORIZONS),
      'controls':len(CONTROLS),'control_names':CONTROLS,'max_mean_error':MAX_BIAS,'max_archived_covariance_error':MAX_OLD,
      'max_conditional_mean_error':MAX_CONDITIONAL,'max_covariance_identity_error':MAX_COV,
      'source_sha256':prepared['source_sha256'],'numpy_version':np.__version__,
      'distributions_sha256':sha(B/'DISTRIBUTIONS.npz'),'unique_cached_Python_toy_reward_calls':32,
      'new_Executor_calls':0,'model_tokenizer_GPU_backward_update_paid_API_calls':0,'retries':0,
      'elapsed_seconds_before_json_write':time.monotonic()-START,
      'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      'scope':'Fixed binary-policy logit moments; oracle controls payFull information; no learning or Qwen Jacobian.'}
    dump('RESULTS.json',result)
    print(json.dumps({k:result[k] for k in ('status','controls','weighted_outcome_vectors','max_mean_error','max_archived_covariance_error','elapsed_seconds_before_json_write','peak_RSS_KiB')}),flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        dump('FAILURE.json',{'status':'STOP_NO_RETRY','error':repr(exc),'controls_passed':CONTROLS,
          'weighted_outcomes':OUTCOMES,'elapsed_seconds':time.monotonic()-START});raise
