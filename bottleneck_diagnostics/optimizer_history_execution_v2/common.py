import hashlib,json,time
from pathlib import Path
from bottleneck_diagnostics.resource_load_v1.controller import host_snapshot,headroom_gib,digest,dump
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
REVIEW=ROOT/'bottleneck_diagnostics/optimizer_history_round1/multiseed_v2'
OUT=BASE/'execution'
def check():
    p=json.loads((REVIEW/'PLAN.json').read_text())
    a=json.loads((BASE/'AUTHORIZATION.json').read_text())
    assert a['approved'] and a['plan_sha256']==digest(REVIEW/'PLAN.json')=='4daf033eaf24c637258227c1a698f5a2ebf919ff514f4da08f54e97de25b081f'
    for group in ('inherited_protocol_sha256','source_evidence_sha256'):
        assert all(digest(ROOT/n)==h for n,h in p[group].items())
    assert all(digest(REVIEW/n)==h for n,h in p['review_sha256'].items())
    assert all(digest(ROOT/n)==h for n,h in a['source_sha256'].items())
    return p
def append(p,v):
    with p.open('a') as f:f.write(json.dumps(v,allow_nan=False)+'\n')
