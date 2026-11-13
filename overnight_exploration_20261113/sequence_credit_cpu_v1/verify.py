"""Finite sequence score identities with Fraction arithmetic, no learned model."""
import datetime,hashlib,itertools,json,os,resource,socket,sys,time
from fractions import Fraction as F
from pathlib import Path
B=Path(__file__).resolve().parent;START=time.monotonic();D=5
CONTROLS=[];WEIGHTED=0
METHODS=('OUTCOME_RAW_SUM','FULL_RAW_SUM','SPARSE_RAW_HT','FULL_TOKEN_MEAN','SPARSE_TOKEN_MEAN_HT',
 'FULL_OMIT_EOS','FULL_CANONICAL_REPLAY_SCORE','FULL_MASK_INVALID_COMPONENT_FIXED_DENOM',
 'FULL_DROP_INVALID_BUNDLE_NORMALIZED','FULL_INDUCED_EFFECTIVE_SCORE_ORACLE')
R=((F(1,5),F(3,5),F(1,10)),(F(3,5),F(1),F(1,4)),(F(1,10),F(1,4),F(0)))
def zero():return [F(0)]*D
def add(a,b):return [x+y for x,y in zip(a,b)]
def sub(a,b):return [x-y for x,y in zip(a,b)]
def scale(a,b):return [x*b for x in a]
def outer(a,b):return [[x*y for y in b] for x in a]
def matrix_zero():return [zero() for _ in range(D)]
def mat_add(a,b):return [add(x,y) for x,y in zip(a,b)]
def mat_sub(a,b):return [sub(x,y) for x,y in zip(a,b)]
def mat_scale(a,b):return [scale(x,b) for x in a]
def check(name,value):
    if not value:raise AssertionError(name)
    CONTROLS.append(name)
def serial(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serial(v) for v in x]
    return x
def save(name,x):
    with (B/name).open('x') as f:json.dump(serial(x),f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def deny(*args,**kwargs):raise RuntimeError('Network/heavy libraries/weights denied in exact CPU gate')
socket.socket.connect=deny;socket.create_connection=deny;socket.getaddrinfo=deny
def audit(event,args):
    if event=='import' and args[0].split('.')[0] in ('torch','transformers','numpy','tokenizers'):deny()
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):deny()
sys.addaudithook(audit);resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2))

def states(p,qa,qb):
    rows=[]
    for choice,stop,prob,eff,ids,valid in (
      (0,True,p[0],0,('EOS',),False),(1,True,p[1]*qa,1,('A','EOS'),True),
      (1,False,p[1]*(1-qa),1,('A','C','EOS'),True),(2,True,p[2]*qb,2,('B','EOS'),True),
      (2,False,p[2]*(1-qb),0,('B','C','EOS'),False)):
        first=[F(int(choice==k))-p[k] for k in range(3)];tail=[F(0),F(0)]
        if choice:tail[choice-1]=F(int(stop))-(qa if choice==1 else qb)
        raw=first+tail;omit=(first if choice else [F(0)]*3)+([F(0)]*2 if stop else tail)
        representative=eff;canonical=[F(int(representative==k))-p[k] for k in range(3)]+[F(0),F(0)]
        if eff:canonical[eff+2]=1-(qa if eff==1 else qb)
        rows.append({'ids':ids,'prob':prob,'effective':eff,'valid':valid,'raw_score':raw,
          'omit_EOS_score':omit,'canonical_replay_score':canonical,'length':len(ids)})
    masses=[sum(x['prob'] for x in rows if x['effective']==e) for e in range(3)]
    induced=[]
    for e in range(3):
        u=zero()
        for x in rows:
            if x['effective']==e:u=add(u,scale(x['raw_score'],x['prob']/masses[e]))
        induced.append(u)
    for row in rows:row['induced_score_oracle']=induced[row['effective']]
    return rows,masses,induced

def analytic(p,qb):
    m=[p[0]+p[2]*(1-qb),p[1],p[2]*qb]
    dg=[p[1]*(F(int(k==1))-p[k]) for k in range(3)]+[F(0),F(0)]
    db=[qb*p[2]*(F(int(k==2))-p[k]) for k in range(3)]+[F(0),p[2]*qb*(1-qb)]
    dm=[scale(add(dg,db),-1),dg,db]
    value=sum(m[i]*m[j]*R[i][j] for i in range(3) for j in range(3));grad=zero()
    for i in range(3):grad=add(grad,scale(dm[i],2*sum(R[i][j]*m[j] for j in range(3))))
    return value,grad,dm

def moments(atoms):
    mass=sum(w for w,v in atoms);mean=zero();second=matrix_zero()
    if not mass:raise RuntimeError('Empty estimator space')
    for w,v in atoms:
        mean=add(mean,scale(v,w/mass));second=mat_add(second,mat_scale(outer(v,v),w/mass))
    cov=mat_sub(second,outer(mean,mean))
    return {'accepted_probability_mass':mass,'mean':mean,'covariance':cov,'trace':sum(cov[i][i] for i in range(D))}

def evaluate(case_id,p,qa,qb,journal):
    global WEIGHTED
    rows,m,induced=states(p,qa,qb);J,target,dm=analytic(p,qb);prefix=str(case_id)+'_'
    check(prefix+'raw_prob',sum(x['prob'] for x in rows)==1)
    check(prefix+'effective_masses',m==[p[0]+p[2]*(1-qb),p[1],p[2]*qb])
    mean_u=zero()
    for x in rows:mean_u=add(mean_u,scale(x['raw_score'],x['prob']))
    check(prefix+'raw_score_zero',mean_u==zero())
    check(prefix+'induced_is_effective_log_derivative',all(induced[e]==scale(dm[e],1/m[e]) for e in range(3)))
    values={name:[] for name in METHODS};raw_extra=matrix_zero();token_extra=matrix_zero();rb_extra=matrix_zero()
    er=F(0)
    for i,x in enumerate(rows):
        for j,y in enumerate(rows):
            if time.monotonic()-START>=28:raise RuntimeError('CPU deadline')
            w=x['prob']*y['prob'];reward=R[x['effective']][y['effective']];er+=w*reward
            baselines=[R[0][y['effective']],R[x['effective']][0]];delta=[reward-b for b in baselines]
            hs=[scale(z['raw_score'],d) for z,d in zip((x,y),delta)]
            ht=[scale(h,F(1,z['length'])) for h,z in zip(hs,(x,y))]
            full=add(*hs);full_token=add(*ht)
            vectors={
              'OUTCOME_RAW_SUM':[(F(1),scale(add(x['raw_score'],y['raw_score']),reward))],
              'FULL_RAW_SUM':[(F(1),full)],'SPARSE_RAW_HT':[(F(1,2),scale(h,2)) for h in hs],
              'FULL_TOKEN_MEAN':[(F(1),full_token)],'SPARSE_TOKEN_MEAN_HT':[(F(1,2),scale(h,2)) for h in ht],
              'FULL_OMIT_EOS':[(F(1),add(*(scale(z['omit_EOS_score'],d) for z,d in zip((x,y),delta))))],
              'FULL_CANONICAL_REPLAY_SCORE':[(F(1),add(*(scale(z['canonical_replay_score'],d) for z,d in zip((x,y),delta))))],
              'FULL_MASK_INVALID_COMPONENT_FIXED_DENOM':[(F(1),add(*(h if z['valid'] else zero() for h,z in zip(hs,(x,y)))))],
              'FULL_DROP_INVALID_BUNDLE_NORMALIZED':[(F(1),full)] if x['valid'] and y['valid'] else [],
              'FULL_INDUCED_EFFECTIVE_SCORE_ORACLE':[(F(1),add(*(scale(z['induced_score_oracle'],d) for z,d in zip((x,y),delta))))]}
            check(prefix+'sparse_raw_pair_'+str(i)+str(j),scale(add(vectors['SPARSE_RAW_HT'][0][1],vectors['SPARSE_RAW_HT'][1][1]),F(1,2))==full)
            check(prefix+'sparse_token_pair_'+str(i)+str(j),scale(add(vectors['SPARSE_TOKEN_MEAN_HT'][0][1],vectors['SPARSE_TOKEN_MEAN_HT'][1][1]),F(1,2))==full_token)
            check(prefix+'invalid_component_zero_credit_'+str(i)+str(j),vectors['FULL_MASK_INVALID_COMPONENT_FIXED_DENOM'][0][1]==full)
            raw_extra=mat_add(raw_extra,mat_scale(outer(sub(*hs),sub(*hs)),w))
            token_extra=mat_add(token_extra,mat_scale(outer(sub(*ht),sub(*ht)),w))
            diff=sub(full,vectors['FULL_INDUCED_EFFECTIVE_SCORE_ORACLE'][0][1]);rb_extra=mat_add(rb_extra,mat_scale(outer(diff,diff),w))
            for name,pieces in vectors.items():
                for conditional,v in pieces:
                    values[name].append((w*conditional,v));WEIGHTED+=1
            if WEIGHTED>20000:raise RuntimeError('Weighted estimator outcome cap')
            record={'case':case_id,'raw_indices':[i,j],'joint_probability':w,'effective':[x['effective'],y['effective']],
              'reward':reward,'baseline_returns':baselines,'estimates':{n:[{'conditional_probability':c,'vector':v} for c,v in a] for n,a in vectors.items()}}
            journal.write(json.dumps(serial(record),separators=(',',':'))+'\n')
    journal.flush();os.fsync(journal.fileno())
    check(prefix+'analytic_return',er==J)
    metrics={name:moments(v) for name,v in values.items()}
    for name,v in metrics.items():
        v['bias']=sub(v['mean'],target);v['squared_bias_norm']=sum(x*x for x in v['bias'])
        check(prefix+'nonnegative_trace_'+name,v['trace']>=0)
    for name in ('OUTCOME_RAW_SUM','FULL_RAW_SUM','SPARSE_RAW_HT','FULL_MASK_INVALID_COMPONENT_FIXED_DENOM','FULL_INDUCED_EFFECTIVE_SCORE_ORACLE'):
        check(prefix+'target_'+name,metrics[name]['mean']==target)
    check(prefix+'true_length_parameter_zero',target[3]==0)
    check(prefix+'token_average_length_bias',metrics['FULL_TOKEN_MEAN']['mean'][3]>0)
    check(prefix+'canonical_replay_length_bias',metrics['FULL_CANONICAL_REPLAY_SCORE']['mean'][3]>0)
    check(prefix+'omit_EOS_length_bias',metrics['FULL_OMIT_EOS']['mean'][3]<0)
    check(prefix+'HT_targets_wrong_Full_too',metrics['SPARSE_TOKEN_MEAN_HT']['mean']==metrics['FULL_TOKEN_MEAN']['mean'])
    check(prefix+'raw_covariance_identity',mat_sub(metrics['SPARSE_RAW_HT']['covariance'],metrics['FULL_RAW_SUM']['covariance'])==raw_extra)
    check(prefix+'wrong_target_covariance_identity',mat_sub(metrics['SPARSE_TOKEN_MEAN_HT']['covariance'],metrics['FULL_TOKEN_MEAN']['covariance'])==token_extra)
    check(prefix+'induced_covariance_identity',mat_sub(metrics['FULL_RAW_SUM']['covariance'],metrics['FULL_INDUCED_EFFECTIVE_SCORE_ORACLE']['covariance'])==rb_extra)
    check(prefix+'Sparse_trace_order',metrics['SPARSE_RAW_HT']['trace']>=metrics['FULL_RAW_SUM']['trace'])
    check(prefix+'induced_trace_order',metrics['FULL_RAW_SUM']['trace']>=metrics['FULL_INDUCED_EFFECTIVE_SCORE_ORACLE']['trace'])
    return {'case':case_id,'p_first':p,'q_A':qa,'q_B':qb,'raw_states':rows,'J':J,'analytic_gradient':target,'metrics':metrics}

def main():
    check('before_cutoff',datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc))
    check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    prepared=json.loads((B/'PREPARED.json').read_text())
    for name,value in prepared['source_sha256'].items():check('source_'+name,hashlib.sha256((B/name).read_bytes()).hexdigest()==value)
    save('ATTEMPT.json',{'one_attempt':True,'pid':os.getpid(),'model_tokenizer_GPU_training_API_calls':0})
    first=((F(1,5),F(1,2),F(3,10)),(F(1,10),F(3,5),F(3,10)),(F(2,5),F(1,5),F(2,5)))
    policies=itertools.product(first,(F(1,5),F(1,2),F(4,5)),(F(1,5),F(1,2),F(4,5)))
    with (B/'estimator_atoms.jsonl').open('x') as journal:cases=[evaluate(i,p,a,b,journal) for i,(p,a,b) in enumerate(policies)]
    check('27_policy_points',len(cases)==27)
    check('no_heavy_import',not any(k in sys.modules for k in ('torch','transformers','numpy','tokenizers')))
    check('artifact_cap_before_result',sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<7*1024**2)
    save('RESULTS.json',{'status':'PASS_EXACT_SEQUENCE_CREDIT_GATE_ONLY','cases':cases,'case_count':27,
      'raw_pairs':675,'weighted_estimator_outcomes':WEIGHTED,'controls':len(CONTROLS),'control_names':CONTROLS,
      'utility_table':R,'elapsed_seconds':time.monotonic()-START,'source_sha256':prepared['source_sha256'],
      'atom_sha256':hashlib.sha256((B/'estimator_atoms.jsonl').read_bytes()).hexdigest(),
      'model_tokenizer_GPU_backward_update_API_calls':0,'retries':0})
    if sum(p.stat().st_size for p in B.rglob('*') if p.is_file())>=8*1024**2:raise RuntimeError('Artifact cap')
if __name__=='__main__':
    try:main()
    except BaseException as exc:save('FAILURE.json',{'status':'STOP_NO_RETRY','error':repr(exc),'controls_passed':CONTROLS,'weighted_outcomes':WEIGHTED});raise
