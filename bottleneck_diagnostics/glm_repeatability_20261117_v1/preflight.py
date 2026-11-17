import ast,hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
    checked={}
    for folder in ('glm_executor_probe_20261117_v3','glm_response_contract_20261117_v1','glm_executor_contract_live_20261117_v1'):
        for f in read(B.parent/folder/'PUBLICATION_MANIFEST.json')['files']:
            assert sha(ROOT/f['path'])==f['sha256'],f['path'];checked[f['path']]=f['sha256']
    assert read(B/'CPU_RESULTS.json')['status']==read(B/'CPU_SCORE_RESULTS.json')['status']=='PASS'
    assert sha(B/'worker.mjs')==sha(B.parent/'glm_executor_contract_live_20261117_v1/worker.mjs')
    assert sha(B/'protocol.mjs')==sha(B.parent/'glm_executor_contract_live_20261117_v1/protocol.mjs')
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    record={'status':'PASS','old_files_verified_unchanged':len(checked),'schedule_sha256':sha(B/'SCHEDULE.json'),'source_sha256':{p.name:sha(p) for p in B.iterdir() if p.suffix in ('.py','.mjs','.md')},'CPU_results_sha256':{n:sha(B/n) for n in ('CPU_RESULTS.json','CPU_SCORE_RESULTS.json')},'API_calls':0,'updates':0}
    with (B/'PREFLIGHT.json').open('x') as f:json.dump(record,f,indent=2)
    print('PASS sealed schedule, historical hashes, CPU gates and source syntax;0API')
if __name__=='__main__':main()
