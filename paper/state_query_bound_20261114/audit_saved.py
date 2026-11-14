"""Independently recompute all saved vertices; no repetition of policy enumeration."""
import gzip,hashlib,json,math,os,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];START=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    r=read(B/'RESULTS.json');manifest=read(B/'SOURCE_MANIFEST.json')
    if r['status']!='PASS_STATE_QUERY_FAMILY_ORACLE_BOUND_NOT_LEARNING':raise RuntimeError('Result gate')
    if not all(sha(ROOT/p)==h for p,h in manifest['source_sha256'].items()):raise RuntimeError('Source changed')
    if sha(B/'VERTICES.jsonl.gz')!=r['vertices_sha256']:raise RuntimeError('Vertex digest')
    old=read(ROOT/'overnight_exploration_20261113/deletion_control_cpu_v1/RESULTS.json')
    moments={(x['policy'],tuple(x['state']),x['family']):x for x in old['records']}
    agg={(x['policy'],x['family']):x for x in old['aggregates']}
    stats={};max_error=0.;n=0
    with gzip.open(B/'VERTICES.jsonl.gz','rt') as f:
      for line in f:
        v=json.loads(line);key=(v['policy'],v['H'],v['panel']);n+=1
        rows=[moments[(v['policy'],s,fam)] for s,fam in zip(((0,0),(0,1),(1,0),(1,1)),v['families'])]
        v0=sum(x['V0'] for x in rows)/4
        T=agg[(v['policy'],'factual')]['IID_state_trace'] if v['panel']=='IID_state_8D' else 0.
        # Alternate form keeps the per-state quadratic rather than the D shortcut.
        variance=T
        for x,q in zip(rows,v['query_mask']):
            lam=-q*x['K']/x['L'];variance+=(x['V0']+2*lam*x['K']+(lam*lam*x['L'] if q else 0))/4
        cost=4+(16/v['H'] if 'state' in v['families'] else 0)+sum(v['query_mask'])
        error=max(abs(variance-v['variance']),abs(cost-v['expected_conditions']),abs(cost*variance-v['product']))
        max_error=max(max_error,error)
        if error>1e-12:raise RuntimeError('Stored vertex mismatch')
        s=stats.setdefault(key,{'count':0,'best':math.inf,'cheap':math.inf,'with_query':math.inf,'best_query_record':None})
        s['count']+=1;s['best']=min(s['best'],v['product'])
        if not any(v['query_mask']):s['cheap']=min(s['cheap'],v['product'])
        elif v['product']<s['with_query']:s['with_query']=v['product'];s['best_query_record']=v
    if n!=90720 or len(stats)!=70 or any(s['count']!=1296 for s in stats.values()):raise RuntimeError('Vertex coverage')
    records=[]
    for p in r['panels']:
        s=stats[(p['policy'],p['H'],p['panel'])]
        if abs(s['best']-p['best_query_and_family_oracle']['product'])>1e-12 or abs(s['cheap']-p['best_state_family_no_query_oracle']['product'])>1e-12:raise RuntimeError('Summary minimum mismatch')
        records.append({'policy':p['policy'],'H':p['H'],'panel':p['panel'],'best_with_query_over_strong_cheap':s['with_query']/s['cheap'],
          'best_with_query':s['best_query_record'],'strict_gain_over_strong_cheap':s['with_query']<s['cheap']-1e-12})
    if any(x['strict_gain_over_strong_cheap'] for x in records):raise RuntimeError('Reported no-gain conclusion not supported')
    audit={'status':'PASS_INDEPENDENT_SAVED_VERTEX_AUDIT','vertices_checked':n,'panels_checked':len(stats),
      'max_alternative_quadratic_error':max_error,'source_checks_unchanged':True,
      'minimum_nonempty_query_ratio':min(x['best_with_query_over_strong_cheap'] for x in records),
      'maximum_nonempty_query_ratio':max(x['best_with_query_over_strong_cheap'] for x in records),
      'panels':records,'elapsed_seconds':time.monotonic()-START,'new_reward_model_tokenizer_GPU_backward_update_paid_API_calls':0}
    dump(B/'AUDIT.json',audit)
    print({k:v for k,v in audit.items() if k!='panels'},flush=True)
if __name__=='__main__':main()
