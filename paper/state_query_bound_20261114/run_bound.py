"""Fixed saved-moment state query bound; no policy/reward enumeration or ML imports."""
import ast,builtins,gzip,hashlib,itertools,json,math,os,resource,sys,time,traceback
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];START=time.monotonic()
H=(1,4,16,64,256);FAMILIES=('factual','rloo','state');STATES=((0,0),(0,1),(1,0),(1,1))
MAPS=tuple(itertools.product(FAMILIES,repeat=4));MASKS=tuple(itertools.product((0,1),repeat=4))
GRID=tuple(itertools.product((0.,.25,.5,.75,1.),repeat=4));CHECKS=0
original_import=builtins.__import__
def guarded(name,*args,**kw):
    if name.split('.')[0] in ('torch','transformers','tokenizers','numpy','peft','bitsandbytes','safetensors','accelerate'):raise RuntimeError('Saved scalar-only bound forbids model/numpy imports')
    return original_import(name,*args,**kw)
builtins.__import__=guarded
def security(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).endswith(('.bin','.pt','.pth','.safetensors','.npz')):raise RuntimeError('No weights or distribution re-enumeration')
    if event in ('subprocess.Popen','socket.connect','socket.getaddrinfo'):raise RuntimeError('No network/subprocess')
sys.addaudithook(security)
resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def check(value):
    global CHECKS
    CHECKS+=1
    if not value:raise AssertionError('Control '+str(CHECKS))
def guard():
    if time.monotonic()-START>=58 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>256*1024:raise RuntimeError('CPU time/RSS cap')
    if sum(p.stat().st_size for p in B.rglob('*') if p.is_file())>12*1024**2:raise RuntimeError('Artifact cap')
def main():
    for p in B.glob('*.py'):ast.parse(p.read_text())
    old=ROOT/'overnight_exploration_20261113/deletion_control_cpu_v1'
    paths=(B/'PLAN.md',Path(__file__),old/'RESULTS.json',old/'TABLES.json',old/'AUDIT.json',old/'PREPARED.json')
    pins={str(p.relative_to(ROOT)):sha(p) for p in paths}
    dump(B/'SOURCE_MANIFEST.json',{'source_sha256':pins,'wall_seconds':60,'cleanup_seconds':5,'RSS_limit_MiB':256,'artifact_limit_bytes':12*1024**2,
      'new_policy_reward_model_tokenizer_GPU_backward_update_paid_API_calls':0,'run_authorization':False})
    dump(B/'ATTEMPT.json',{'attempt':1,'pid':os.getpid(),'scope':'Saved scalar/matrix moments only'})
    data=read(old/'RESULTS.json');check(data['status']=='PASS_SAVED_DELETION_CONTROL_ORACLE_BOUND_NOT_LEARNING')
    check(sha(old/'RESULTS.json')==read(old/'AUDIT.json')['member_sha256']['RESULTS.json'])
    policies=list(dict.fromkeys(r['policy'] for r in data['records']));check(len(policies)==7 and len(data['records'])==84)
    rows={(r['policy'],tuple(r['state']),r['family']):r for r in data['records']}
    max_moment_error=0.
    for r in rows.values():
        v=sum(r['CovY'][i][i] for i in range(2));k=sum(r['CovYZ'][i][i] for i in range(2));ell=sum(r['EZZ'][i][i] for i in range(2))
        err=max(abs(v-r['V0']),abs(k-r['K']),abs(ell-r['L']),abs(k*k/ell-r['D']))
        max_moment_error=max(max_moment_error,err);check(err<1e-12)
        check(ell>0 and k*k<=v*ell+1e-12 and max(map(abs,r['mean_Z']))<1e-12)
        check(0<=-k/ell<=1)
    uniform=[];panels=[];grid_count=vertex_count=0;worst_grid_gap=0.;max_uniform_error=0.;max_state_noise_error=0.
    vertex_path=B/'VERTICES.jsonl.gz'
    with vertex_path.open('xb') as raw:
      with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as log:
       for policy in policies:
        means=[rows[(policy,s,'factual')]['mean_Y'] for s in STATES]
        for s,mu in zip(STATES,means):
            for family in FAMILIES:check(max(abs(a-b) for a,b in zip(mu,rows[(policy,s,family)]['mean_Y']))<1e-12)
        T=3/16*sum(sum(x*x for x in mu) for mu in means)
        old_agg={a['family']:a for a in data['aggregates'] if a['policy']==policy}
        max_state_noise_error=max(max_state_noise_error,max(abs(T-a['IID_state_trace']) for a in old_agg.values()))
        check(max(abs(T-a['IID_state_trace']) for a in old_agg.values())<1e-12)
        for horizon in H:
         for kind,extra in (('conditional_state_average',0.),('IID_state_8D',T)):
          guard();all_vertices=[];cheap=[];uniform_endpoints=[]
          for family_map in MAPS:
            group=[rows[(policy,s,f)] for s,f in zip(STATES,family_map)]
            setup=16 if 'state' in family_map else 0;c0=4+setup/horizon
            v0=sum(r['V0'] for r in group)/4+extra;d=tuple(r['K']**2/r['L']/4 for r in group)
            check(all(x>=0 for x in d))
            vertices=[]
            for mask in MASKS:
                cost=c0+sum(mask);variance=v0-sum(q*x for q,x in zip(mask,d));product=cost*variance
                check(variance>=-1e-12)
                v={'policy':policy,'H':horizon,'panel':kind,'families':family_map,'query_mask':mask,
                  'setup_labels':setup,'expected_conditions':cost,'variance':variance,'product':product}
                log.write(json.dumps(v,separators=(',',':'),allow_nan=False).encode()+b'\n');vertex_count+=1
                vertices.append(v);all_vertices.append(v)
                if not any(mask):cheap.append(v)
                if len(set(family_map))==1 and (not any(mask) or all(mask)):uniform_endpoints.append(v)
            best=min(vertices,key=lambda v:v['product'])['product']
            # Entire five-point-per-coordinate grid is independent of the vertex proof.
            for q0,q1,q2,q3 in GRID:
                value=(c0+q0+q1+q2+q3)*(v0-q0*d[0]-q1*d[1]-q2*d[2]-q3*d[3])
                grid_count+=1;gap=value-best;worst_grid_gap=min(worst_grid_gap,gap)
                if gap < -1e-12:raise RuntimeError('Interior grid beats vertex minimum')
            if len(set(family_map))==1:
                family=family_map[0];a=old_agg[family]
                prior=next(p for p in a['panels'] if p['horizon']==horizon and p['variance_panel']==kind and p['coefficient_mode']=='state_specific_coefficients')
                p0=next(v for v in vertices if not any(v['query_mask']))['product']
                p1=next(v for v in vertices if all(v['query_mask']))['product']
                err=max(abs(p0-prior['no_query_product']),abs(p1-prior['always_query_oracle_product']))
                max_uniform_error=max(max_uniform_error,err);check(err<1e-12)
                own_best=min(vertices,key=lambda v:v['product'])
                uniform.append({'policy':policy,'H':horizon,'panel':kind,'family':family,'own_no_query':p0,
                  'uniform_endpoint_min':min(p0,p1),'best_state_mask':own_best,'state_mask_over_no_query':own_best['product']/p0})
          best=min(all_vertices,key=lambda v:v['product']);best_cheap=min(cheap,key=lambda v:v['product'])
          best_uniform=min(uniform_endpoints,key=lambda v:v['product'])
          factual=next(v for v in cheap if v['families']==('factual',)*4)
          best_single=min((v for v in cheap if len(set(v['families']))==1),key=lambda v:v['product'])
          panels.append({'policy':policy,'H':horizon,'panel':kind,'best_query_and_family_oracle':best,
            'best_state_family_no_query_oracle':best_cheap,'best_uniform_family_endpoint':best_uniform,
            'fixed_factual_no_query':factual['product'],'best_single_family_no_query':best_single['product'],
            'best_over_strong_cheap':best['product']/best_cheap['product'],
            'best_over_fixed_factual':best['product']/factual['product'],
            'best_over_uniform_endpoint':best['product']/best_uniform['product'],
            'strict_query_subset':0<sum(best['query_mask'])<4,'queries_used':sum(best['query_mask']),
            'beneficial_over_strong_cheap':best['product']<best_cheap['product']-1e-12})
      raw.flush();os.fsync(raw.fileno())
    check(vertex_count==90720 and grid_count==3543750 and len(panels)==70 and len(uniform)==210)
    for p,h in pins.items():check(sha(ROOT/p)==h)
    from fractions import Fraction as F
    pnone=F(4);psubset=F(5)*(1-F(9,10)/4);pall=F(8)*(1-F(9,10)/4)
    check(psubset==F(31,8) and psubset<pnone<pall)
    fixture={'kind':'Analytic zero-mean control fixture, not policy/task evidence','V0_each_state':1,
      'K_states':[-3,0,0,0],'L_states':[10,1,1,1],'C0':4,'C1_per_queried_group':4,
      'none_product':str(pnone),'query_only_state00_product':str(psubset),'query_all_product':str(pall),
      'construction':'At00 Z=-3Y+W; elsewhere Z=W. Independent zero-mean unit-variance Y,W.'}
    guard();result={'status':'PASS_STATE_QUERY_FAMILY_ORACLE_BOUND_NOT_LEARNING','policies':policies,'states':STATES,'families':FAMILIES,'horizons':H,
      'panels':panels,'within_family_panels':uniform,'controls':CHECKS,'vertices':vertex_count,'grid_products_checked':grid_count,
      'max_moment_error':max_moment_error,'max_uniform_reference_error':max_uniform_error,'max_state_noise_error':max_state_noise_error,
      'minimum_grid_minus_vertex':worst_grid_gap,'vertices_sha256':sha(vertex_path),'elapsed_seconds':time.monotonic()-START,
      'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'source_checks_unchanged':True,
      'oracle_calibration_cost':'Excluded; family and coefficient selection is free oracle, not a deployable method',
      'table_cost':'Full16 setup labels/H whenever any state family is selected, including no-query control',
      'state_subset_counterexample':fixture,
      'new_policy_reward_model_tokenizer_GPU_backward_update_paid_API_calls':0,'run_authorization':False}
    dump(B/'RESULTS.json',result)
    brief=[p for p in panels if p['H']==64]
    dump(B/'H64.json',brief)
    print({k:result[k] for k in ('status','controls','vertices','grid_products_checked','max_moment_error','max_uniform_reference_error','max_state_noise_error','elapsed_seconds','peak_RSS_KiB')},flush=True)
if __name__=='__main__':
    try:main()
    except BaseException as exc:
        dump(B/'FAILURE.json',{'status':'STOP_CPU_BOUND_FAILURE','error':repr(exc),'traceback':traceback.format_exc(),'controls':CHECKS});raise
