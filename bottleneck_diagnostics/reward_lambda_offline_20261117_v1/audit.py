import ast,csv,hashlib,json,sys
from fractions import Fraction as F
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    r=json.loads((B/'RESULTS.json').read_text());m=json.loads((B/'SOURCE_MANIFEST.json').read_text())
    for p,h in m['files'].items():assert sha(ROOT/p)==h
    count=0
    for s in r['sets']:
        assert s['N']==len(s['tasks'])>0
        for row in s['rows']:
            resc,reg,n=row['rescues'],row['regressions'],row['N']
            assert resc+reg<=n and resc<=n-row['parent_correct'] and reg<=row['parent_correct']
            assert row['candidate_correct']-row['parent_correct']==resc-reg
            previous=None
            for lam in (F(0),F(1,2),F(1)):
                key=str(float(lam));v=(F(resc)-(1+lam)*reg)/n
                assert str(v)==row['score_exact_'+key] and float(v)==row['score_'+key]
                assert row['rank_'+key]==1+sum(x['score_'+key]>float(v) for x in s['rows'])
                if previous is not None:assert v<=previous
                previous=v
            if row['is_noop']:assert resc==reg==0
            if n==2 and resc>reg:assert reg==0
            count+=1
    assert count==212 and len(r['sets'])==42
    assert any(s['N']==48 for s in r['sets'])
    assert len(r['unrankable_sets'])==2
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    assert not any(x in sys.modules for x in ('torch','transformers','peft','bitsandbytes'))
    with (B/'AUDIT.json').open('x') as f:json.dump({'status':'PASS_CPU_READ_ONLY_RESCORING_AUDIT','source_files_rechecked':len(m['files']),'candidate_rows_checked':count,'sets':len(r['sets']),'exact_fraction_identity_and_ranks_checked':True,'scores_monotonic_in_lambda':True,'N2_positive_net_no_regression_checked':True,'model_loads':0,'GPU_operations':0,'backwards':0,'updates':0,'paid_API_calls':0},f,indent=2)
    print('PASS',len(m['files']),'source hashes;',count,'exact reward/rank rows; no model imports')
if __name__=='__main__':main()
