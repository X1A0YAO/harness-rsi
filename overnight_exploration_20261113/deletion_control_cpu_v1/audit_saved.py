"""Check saved coefficient moments and cost quadratics; no policy or query replay."""
import hashlib,json,os,resource,socket,sys,time,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent.parent;P=B.parent/'residual_credit_cpu_v1';START=time.monotonic()
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
def deny(*a,**k):raise RuntimeError('Saved audit forbids network/ML')
socket.socket.connect=deny;socket.getaddrinfo=deny;socket.create_connection=deny
def audit(event,args):
    if event=='import' and args[0].split('.')[0] in ('torch','transformers','tokenizers','peft'):deny()
sys.addaudithook(audit)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,value):
    with (B/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def main():
    import numpy as np
    result=json.loads((B/'RESULTS.json').read_text());old=json.loads((P/'RESULTS.json').read_text());prepared=json.loads((B/'PREPARED.json').read_text())
    assert all(sha(ROOT/n)==h for n,h in prepared['source_sha256'].items())
    families={'factual':('Outcome_factual','R_factual'),'rloo':('O','R_rloo'),'state':('Outcome_state','R_state')}
    max_scalar=max_matrix=0.;mixtures=0
    with np.load(P/'DISTRIBUTIONS.npz',allow_pickle=False) as data:
        for row in result['records']:
            cheap,resid=families[row['family']];prefix='c'+str(row['case']).zfill(2)
            y=data[prefix+'_g_'+cheap];r=data[prefix+'_g_'+resid];w=data[prefix+'_ws'];z=r-np.repeat(y,16,axis=0)
            ell=float(np.einsum('n,nj,nj->',w,z,z));origin=old['per_state'][row['case']]['metrics']
            v0=origin[cheap]['raw']['trace'];k=(origin[resid]['raw']['trace']-v0-ell)/2
            err=max(abs(ell-row['L']),abs(k-row['K']),abs(v0-row['V0']));max_scalar=max(max_scalar,err);assert err<1e-12
            assert abs(row['D']-row['K']**2/row['L'])<1e-12
            a=np.array(row['CovY']);c=np.array(row['CovYZ']);b=np.array(row['EZZ'])
            for saved in row['direct_mixture_checks']:
                q=saved['q'];coef=saved['lambda'];formula=a+coef*(c+c.T)+coef**2*b/q
                err=float(np.max(abs(formula-np.array(saved['covariance']))));max_matrix=max(max_matrix,err);assert err<1e-12;mixtures+=1
            if time.monotonic()-START>28:raise RuntimeError('Audit time bound')
    assert mixtures==504
    tables=[];counts=[]
    for a in result['aggregates']:
        row={'policy':a['policy'],'family':a['family'],'lambda_global_q1':a['lambda_star_global_q1'],
          'lambda_states_q1':a['lambda_star_state_q1']}
        parent=next(x for x in old['aggregates'] if x['policy']==a['policy'])
        for mode in ('global_coefficient','state_specific_coefficients'):
            for panel in ('conditional_state_average','IID_state_8D'):
                x=next(x for x in a['panels'] if x['horizon']==64 and x['coefficient_mode']==mode and x['variance_panel']==panel)
                vkey='within_variance_times_cost' if panel=='conditional_state_average' else 'IID_variance_times_cost'
                cheapmin=min(parent['methods'][m]['amortized']['64'][vkey] for m in ('O','Outcome_factual','Outcome_state'))
                row[mode+'_'+panel]={'always_query_over_own_cheap':x['always_query_oracle_product']/x['no_query_product'],
                  'extra_cost_allowance':x['maximum_additional_cost_if_query_all'],
                  'best_endpoint_over_best_tested_cheap':min(x['no_query_product'],x['always_query_oracle_product'])/cheapmin,
                  'always_query_better_with_free_oracle':x['always_query_better_with_free_oracle']}
        tables.append(row)
    for h in (1,4,16,64,256):
        for mode in ('global_coefficient','state_specific_coefficients'):
            for panel in ('conditional_state_average','IID_state_8D'):
                record={'horizon':h,'mode':mode,'variance_panel':panel,'families':{}}
                for family in families:
                    rows=[next(p for p in a['panels'] if p['horizon']==h and p['coefficient_mode']==mode and p['variance_panel']==panel)
                      for a in result['aggregates'] if a['family']==family]
                    record['families'][family]={'free_oracle_query_all_better_than_own_cheap_points':sum(x['always_query_better_with_free_oracle'] for x in rows),'finite_policies':7}
                counts.append(record)
    archive=B/'COMPLETE_BOUND_LOGS.zip';files=('RESULTS.json','PREPARED.json','ATTEMPT.json','cpu.log','exit_code')
    members={n:sha(B/n) for n in files}
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n in files:z.write(B/n,n)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==set(members) and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in members.items())
    assert not any(k in sys.modules for k in ('torch','transformers','tokenizers','peft'))
    audit={'status':'PASS_SAVED_MOMENT_AND_QUADRATIC_AUDIT','sources_unchanged':True,'new_reward_model_GPU_training':0,
      'policy_or_query_enumeration_repeated':False,'alternative_K_L_records':84,'direct_covariances_checked':mixtures,
      'max_alternative_scalar_error':max_scalar,'max_formula_matrix_error':max_matrix,
      'archive':archive.name,'archive_bytes':archive.stat().st_size,'archive_sha256':sha(archive),'member_sha256':members,
      'elapsed_seconds':time.monotonic()-START}
    dump('AUDIT.json',audit);dump('TABLES.json',{'status':'ORACLE_BOUNDS_NOT_DEPLOYABLE_RESULTS','horizon64':tables,'all_horizon_counts':counts,
      'coefficient_calibration_cost':'excluded/unmeasured; gains are optimistic bounds','input_data_parent':'residual_credit_cpu_v1',
      'bounded_counterfixture':result['bounded_coefficient_counterfixture']})
if __name__=='__main__':main()
