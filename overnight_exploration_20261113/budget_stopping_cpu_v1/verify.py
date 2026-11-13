"""Exact rational toy paths. No random sampling, numerical optimizer or model."""
import datetime,hashlib,json,os,resource,socket,sys,time
from fractions import Fraction as F
from pathlib import Path
B=Path(__file__).resolve().parent;START=time.monotonic()
def save(name,value):
    with (B/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def deny(*args,**kwargs):raise RuntimeError('No network in exact CPU diagnostic')
socket.socket.connect=deny;socket.create_connection=deny;socket.getaddrinfo=deny
resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2))
NODES=0;PATHS=0;CONTROLS=[]
def check(name,value):
    if not value:raise AssertionError(name)
    CONTROLS.append(name)
def enumerate_paths(p,budget,mode):
    paths=[]
    def visit(rem,n,total,probability,attempts):
        global NODES,PATHS
        NODES+=1
        if time.monotonic()-START>=28:raise RuntimeError('CPU deadline')
        terminal=rem<1 if mode=='POST_DRAW_ACCEPT_IF_FITS' else (rem<2 if mode=='PREDICTABLE_MAX_RESERVE' else n>=budget//2)
        if terminal:
            PATHS+=1
            if PATHS>100000:raise RuntimeError('Path cap')
            paths.append((probability,n,total,budget-rem,attempts));return
        for a,prob in ((0,1-p),(1,p)):
            cost=1+a;h=F(a)*(a-p)
            if mode=='POST_DRAW_ACCEPT_IF_FITS' and cost>rem:
                PATHS+=1
                if PATHS>100000:raise RuntimeError('Path cap')
                paths.append((probability*prob,n,total,budget-rem,attempts+1))
            else:visit(rem-cost,n+1,total+h,probability*prob,attempts+1)
    visit(budget,0,F(0),F(1),0)
    check('probability_'+str(p)+'_'+str(budget)+'_'+mode,sum(x[0] for x in paths)==1)
    check('cost_'+str(p)+'_'+str(budget)+'_'+mode,all(0<=x[3]<=budget for x in paths))
    empty=sum(x[0] for x in paths if x[1]==0);en=sum(prob*n for prob,n,h,c,a in paths)
    total=sum(prob*h for prob,n,h,c,a in paths);mu=p*(1-p)
    mean=None if empty==1 else sum(prob*h/n for prob,n,h,c,a in paths if n)/(1-empty)
    row={'p':p,'B':budget,'mode':mode,'target_gradient':mu,'terminal_paths':len(paths),
      'P_zero_completed':empty,'E_N':en,'E_sum_h':total,'E_cost':sum(prob*c for prob,n,h,c,a in paths),
      'E_proposal_attempts_unpriced':sum(prob*a for prob,n,h,c,a in paths),
      'E_sample_mean_given_nonempty':mean,'sample_mean_bias_given_nonempty':None if mean is None else mean-mu,
      'ratio_E_sum_over_E_N':None if en==0 else total/en,'aggregate_residual':total-mu*en}
    if mode=='PREDICTABLE_MAX_RESERVE':check('predictable_identity_'+str(p)+'_'+str(budget),row['aggregate_residual']==0)
    if mode=='FIXED_N' and en>0:check('fixed_N_mean_'+str(p)+'_'+str(budget),mean==mu)
    return row
def jsonable(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,dict):return {k:jsonable(v) for k,v in x.items()}
    if isinstance(x,list):return [jsonable(v) for v in x]
    return x
def main():
    check('before_cutoff',datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc))
    check('CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    check('no_previous_attempt',not (B/'RESULTS.json').exists() and not (B/'FAILURE.json').exists())
    prepared=json.loads((B/'PREPARED.json').read_text())
    for name,value in prepared['source_sha256'].items():check('source_'+name,sha(B/name)==value)
    save('ATTEMPT.json',{'one_attempt':True,'pid':os.getpid(),'parameter_updates':0,'model_loads':0})
    modes=('POST_DRAW_ACCEPT_IF_FITS','PREDICTABLE_MAX_RESERVE','FIXED_N')
    rows=[enumerate_paths(F(k,10),budget,mode) for k in range(1,10) for budget in range(1,9) for mode in modes]
    select=lambda p,b,m:next(x for x in rows if x['p']==p and x['B']==b and x['mode']==m)
    for k in range(1,10):
        r=select(F(k,10),1,modes[0]);check('postdraw_B1_'+str(k),r['P_zero_completed']==F(k,10) and r['E_sample_mean_given_nonempty']==0)
    r=select(F(1,2),3,modes[1])
    check('reserve_random_denominator_counterexample',r['E_sample_mean_given_nonempty']==F(5,16) and r['target_gradient']==F(1,4) and r['aggregate_residual']==0)
    g=[F(1),F(1)];prob=[F(1,2),F(1,2)];costs=[1,2]
    def component_boundary(budget):
        mass=sum(prob[i] for i in range(2) if costs[i]<=budget)
        mean=[prob[i]*(g[i]/prob[i]) if costs[i]<=budget else F(0) for i in range(2)]
        conditional=[x/mass for x in mean] if mass else None
        resampled=[(prob[i]/mass)*(g[i]/(prob[i]/mass)) if costs[i]<=budget else F(0) for i in range(2)]
        return mean,conditional,resampled
    one=component_boundary(1);two=component_boundary(2)
    components={'target':g,'uniform_inclusion':prob,'costs':costs,
      'budget1_zero_on_discard_mean':one[0],'budget1_conditional_on_accept_mean':one[1],
      'budget2_one_group_mean':two[0],'budget1_restricted_resample_mean':one[2],
      'warning':'Action/credit information is artificial and known here; not an actual evaluator or free model-cost claim.'}
    check('HT_uncensored_mean',two[0]==g)
    check('HT_budget1_zero_on_discard',one[0]==[F(1),F(0)])
    check('HT_budget1_conditional',one[1]==[F(2),F(0)] and one[2]==[F(1),F(0)])
    check('no_heavy_imports',not any(k in sys.modules for k in ('torch','transformers','tokenizers','numpy')))
    save('RESULTS.json',jsonable({'status':'PASS_EXACT_BUDGET_BOUNDARY_ENUMERATION_ONLY','cases':rows,
      'component_example':components,'case_count':len(rows),'terminal_paths':PATHS,'visited_nodes':NODES,
      'controls':len(CONTROLS),'control_names':CONTROLS,'elapsed_seconds':time.monotonic()-START,
      'source_sha256':prepared['source_sha256'],'actual_model_tokenizer_GPU_training_API_calls':0,'retries':0}))
if __name__=='__main__':
    try:main()
    except BaseException as exc:save('FAILURE.json',{'status':'STOP_NO_RETRY','error':repr(exc),'controls_passed':CONTROLS,'terminal_paths':PATHS});raise
