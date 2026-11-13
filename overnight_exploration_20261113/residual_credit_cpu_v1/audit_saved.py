"""Audit stored arrays only; no reward import or policy/selection re-enumeration."""
import hashlib,json,os,resource,socket,sys,time,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent.parent;START=time.monotonic()
resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def deny(*a,**k):raise RuntimeError('No ML/network/weight reads in saved audit')
socket.socket.connect=deny;socket.create_connection=deny;socket.getaddrinfo=deny
def audit(event,args):
    if event=='import' and args[0].split('.')[0] in ('torch','transformers','tokenizers','peft'):deny()
    if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.pt','.pth','.safetensors','.bin')):deny()
sys.addaudithook(audit)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,x):
    with (B/name).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def main():
    import numpy as np
    r=json.loads((B/'RESULTS.json').read_text());prepared=json.loads((B/'PREPARED.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in prepared['source_sha256'].items())
    assert sha(B/'DISTRIBUTIONS.npz')==r['distributions_sha256']
    raw_tables=clipped_tables=0;max_mean=max_cov=0.
    with np.load(B/'DISTRIBUTIONS.npz',allow_pickle=False) as data:
        for row in r['per_state']:
            prefix='c'+str(row['case']).zfill(2)
            for method,metric in row['metrics'].items():
                v=data[prefix+'_g_'+method];w=data[prefix+('_wg' if len(v)==256 else '_ws')]
                assert v.dtype==w.dtype==np.dtype('float64') and v.shape in ((256,2),(4096,2)) and abs(w.sum()-1)<1e-12
                def compare(values,target):
                    nonlocal max_mean,max_cov
                    mean=np.einsum('n,nj->j',w,values)
                    second=np.einsum('n,ni,nj->ij',w,values,values);cov=second-np.outer(mean,mean)
                    me=float(np.max(abs(mean-np.asarray(target['mean']))));ce=float(np.max(abs(cov-np.asarray(target['covariance']))))
                    max_mean=max(max_mean,me);max_cov=max(max_cov,ce)
                    assert me<1e-12 and ce<1e-12
                compare(v,metric['raw']);raw_tables+=1
                norms=np.sqrt(np.square(v).sum(1))
                for cap in r['clips']:
                    clipped=v*np.minimum(1,cap/np.maximum(norms,1e-300))[:,None]
                    compare(clipped,metric['logit_radial_clip'][str(cap)]);clipped_tables+=1
                    assert abs(float(w[norms>cap].sum())-metric['logit_radial_clip'][str(cap)]['probability_clipped'])<1e-12
                if time.monotonic()-START>58:raise RuntimeError('Saved audit deadline')
                if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>512*1024:raise RuntimeError('Saved audit RSS cap')
    assert raw_tables==364 and clipped_tables==1092
    # Algebraic accounting from saved variances. This is explicitly post-enumeration
    # descriptive reporting, not a new estimator/learning or significance test.
    budget_panels=[]
    for agg in r['aggregates']:
        record={'policy':agg['policy'],'budgets':{}}
        for t in r['horizons']:
            budget=4*t;panel={}
            for method,m in agg['methods'].items():
                groups=max(0,(budget-m['setup'])//m['cost']);spent=m['setup']+groups*m['cost'] if budget>=m['setup'] else 0
                panel[method]={'completed_groups':groups,'conditions_spent':spent,'unused_budget':budget-spent,
                  'within_trace_of_mean':m['within_state_trace']/groups if groups else None,
                  'IID_state_trace_of_mean':m['IID_state_total_trace_8D']/groups if groups else None}
            record['budgets'][str(budget)]=panel
        budget_panels.append(record)
    comparisons=[]
    for t in r['horizons']:
        panel={'horizon_groups':t,'finite_policies':7,'pairs':{}}
        for a,b in (('R_factual','S'),('R_rloo','S'),('R_state','S'),('R_factual','Outcome_factual'),('R_state','Outcome_state'),('Outcome_factual','O')):
            pairs=[]
            for agg in r['aggregates']:
                va=agg['methods'][a]['amortized'][str(t)]['within_variance_times_cost'];vb=agg['methods'][b]['amortized'][str(t)]['within_variance_times_cost']
                pairs.append({'policy':agg['policy'],'ratio':va/vb,'smaller':va<vb-1e-12})
            panel['pairs'][a+'_vs_'+b]={'strictly_smaller_points':sum(x['smaller'] for x in pairs),'ratios':pairs}
        comparisons.append(panel)
    files=('RESULTS.json','DISTRIBUTIONS.npz','REFERENCE_BASELINES.json','PREPARED.json','ATTEMPT.json','cpu.log','exit_code')
    members={n:sha(B/n) for n in files};archive=B/'COMPLETE_LOGS_AND_DISTRIBUTIONS.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n in files:z.write(B/n,n)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==set(members)
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in members.items())
    assert sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<32*1024**2
    assert not any(k in sys.modules for k in ('torch','transformers','tokenizers','peft'))
    summary={'status':'PASS_SAVED_ARRAY_MOMENTS_AND_LOSSLESS_ARCHIVE','source_unchanged':True,
      'policy_enumeration_repeated':False,'new_reward_Executor_model_tokenizer_API_training':0,
      'raw_tables_audited':raw_tables,'clipped_tables_audited':clipped_tables,
      'max_independent_mean_difference':max_mean,'max_independent_covariance_difference':max_cov,
      'archive':archive.name,'archive_bytes':archive.stat().st_size,'archive_sha256':sha(archive),'member_sha256':members,
      'main_enumeration_seconds':r['elapsed_seconds_before_json_write'],'audit_seconds':time.monotonic()-START,
      'main_controls':r['controls'],'within_cost_pair_comparisons':comparisons,
      'aggregates':r['aggregates'],'common_budget_panels_DESCRIPTIVE_POST_ENUMERATION':budget_panels,
      'limits':'No learned predictor, actual inference costs, LoRA covariance, SGD/AdamW learning or transfer.'}
    dump('AUDIT.json',{k:v for k,v in summary.items() if k not in ('aggregates','within_cost_pair_comparisons','common_budget_panels_DESCRIPTIVE_POST_ENUMERATION')})
    dump('RESULTS_SUMMARY.json',summary)
if __name__=='__main__':main()
