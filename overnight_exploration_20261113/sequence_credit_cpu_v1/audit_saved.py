"""Centered moments and closed-form checks of saved atoms; no policy rerun."""
import hashlib,json,os,resource,sys,time,zipfile
from fractions import Fraction as F
from pathlib import Path
B=Path(__file__).resolve().parent;START=time.monotonic()
resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,x):
    with (B/name).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def main():
    prepared=json.loads((B/'PREPARED.json').read_text());r=json.loads((B/'RESULTS.json').read_text())
    assert all(sha(B/n)==h for n,h in prepared['source_sha256'].items())
    assert sha(B/'estimator_atoms.jsonl')==r['atom_sha256']
    groups={i:[] for i in range(27)}
    for line in (B/'estimator_atoms.jsonl').read_text().splitlines():
        x=json.loads(line);groups[x['case']].append(x)
    methods=tuple(r['cases'][0]['metrics']);classification={n:{'exact_target_mean':0,'nonzero_q_A_mean':0} for n in methods}
    atom_count=0;weighted=0;moments=0
    for case in r['cases']:
        rows=groups[case['case']];assert len(rows)==25;atom_count+=len(rows)
        assert sum(F(x['joint_probability']) for x in rows)==1
        target=list(map(F,case['analytic_gradient']))
        for name in methods:
            atoms=[(F(x['joint_probability'])*F(a['conditional_probability']),list(map(F,a['vector'])))
              for x in rows for a in x['estimates'][name]]
            weighted+=len(atoms);mass=sum(w for w,v in atoms)
            mean=[sum(w*v[k] for w,v in atoms)/mass for k in range(5)]
            centered=[[sum(w*(v[i]-mean[i])*(v[j]-mean[j]) for w,v in atoms)/mass for j in range(5)] for i in range(5)]
            metric=case['metrics'][name]
            assert mean==list(map(F,metric['mean']))
            assert centered==[list(map(F,row)) for row in metric['covariance']]
            assert sum(centered[i][i] for i in range(5))==F(metric['trace'])
            assert mass==F(metric['accepted_probability_mass'])
            assert sum((a-b)**2 for a,b in zip(mean,target))==F(metric['squared_bias_norm'])
            classification[name]['exact_target_mean']+=int(mean==target)
            classification[name]['nonzero_q_A_mean']+=int(mean[3]!=0)
            moments+=1
        p=list(map(F,case['p_first']));qa=F(case['q_A']);qb=F(case['q_B'])
        m=(p[0]+p[2]*(1-qb),p[1],p[2]*qb)
        difference=F(2,5)*(m[0]+m[1])+F(3,20)*m[2]
        assert F(case['metrics']['FULL_TOKEN_MEAN']['mean'][3])==p[1]*qa*(1-qa)*difference/3
        assert F(case['metrics']['FULL_OMIT_EOS']['mean'][3])==-2*p[1]*qa*(1-qa)*difference
        assert F(case['metrics']['FULL_CANONICAL_REPLAY_SCORE']['mean'][3])==2*p[1]*(1-qa)*difference
        assert F(case['metrics']['FULL_DROP_INVALID_BUNDLE_NORMALIZED']['accepted_probability_mass'])==(p[1]+p[2]*qb)**2
        if time.monotonic()-START>28:raise RuntimeError('Saved audit time bound')
    assert atom_count==675 and weighted==7668 and moments==270
    assert not any(k in sys.modules for k in ('torch','transformers','numpy','tokenizers'))
    files=('RESULTS.json','estimator_atoms.jsonl','ATTEMPT.json','cpu.log','exit_code','PREPARED.json')
    members={n:sha(B/n) for n in files};archive=B/'COMPLETE_EXACT_LOGS.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n in files:z.write(B/n,n)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==set(members)
        assert all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in members.items())
    summary={'status':'PASS_SAVED_CENTERED_MOMENTS_AND_CLOSED_FORMS','source_unchanged':True,
      'enumeration_repeated':False,'heavy_imports_new_model_tokenizer_API_training':0,
      'policy_points':27,'raw_pairs':675,'weighted_estimator_outcomes':weighted,'moment_tables_recomputed':moments,
      'classification':classification,'representative_case_4':r['cases'][4],
      'enumeration_seconds':r['elapsed_seconds'],'saved_audit_seconds':time.monotonic()-START,
      'archive':archive.name,'archive_bytes':archive.stat().st_size,'archive_sha256':sha(archive),'member_sha256':members,
      'limitations':'Artificial exact policy, not Qwen/KL/PPO implementation, task performance, learned length effect or transfer.'}
    dump('AUDIT.json',{k:v for k,v in summary.items() if k!='representative_case_4'})
    dump('RESULTS_SUMMARY.json',summary)
if __name__=='__main__':main()
