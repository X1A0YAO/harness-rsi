"""CPU freeze first; only a CPU pass can reserve the last night probe."""
import argparse,ast,datetime,sys
from anchor_common import B,N,ROOT,PREVIOUS,MODEL_SCOPE,SPLITS,read,sha,digest,dump,verify
def main(stage):
    if stage=='CPU':
        pins=dict(read(PREVIOUS/'IMPLEMENTATION.json')['source_sha256'])
        for p in B.glob('*.py'):ast.parse(p.read_text());pins[str(p.relative_to(ROOT))]=sha(p)
        extra=[B/'PLAN.md',N/'AUTHORIZATION.json',N/'night_ledger.py',N/'night_trace.py',MODEL_SCOPE,SPLITS,
          ROOT/'overnight_exploration_20261113/frozen_pilot_ready_v1/gpu_execution/flow/events.jsonl']
        extra += [PREVIOUS/n for n in ('IMPLEMENTATION.json','CPU_RESULTS.json','ANALYSIS.json','REAL_EXIT.json','real_execution/prepared_requests.json','real_execution/worker_summary.json')]
        prior=read(PREVIOUS/'real_execution/prepared_requests.json')
        extra += [PREVIOUS/f"real_execution/flow/response_{q['receipt']:02d}.json" for q in prior if q['metadata']['condition']=='S1']
        for p in extra:pins[str(p.relative_to(ROOT))]=sha(p)
        for p,h in pins.items():
            if sha(ROOT/p)!=h:raise RuntimeError('Source changed '+p)
            # Historical failures are immutable evidence, not executable dependencies.
        dump(B/'IMPLEMENTATION.json',{'source_sha256':pins,'scope':'Conditional draft-anchor probe; A8 then at most B24; no updates',
          'CPU_wall_seconds':120,'CPU_repair_round':2,'preserved_failed_preparation':'probe4_draft_anchor_v1/prepare.log'})
        dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'note':'No REAL reservation before CPU pass'})
        print({'status':'SYNTAX_PASS_CPU_FROZEN','source_pins':len(pins)},flush=True)
    else:
        impl=verify();cpu=read(B/'CPU_RESULTS.json')
        if cpu['status']!='PASS_CPU_INTEGRATION' or cpu['implementation_sha256']!=digest(impl):raise RuntimeError('CPU gate')
        sys.path.insert(0,str(N));from night_ledger import reserve
        caps={'wall_seconds':1800,'requests':32,'new_tokens':5632,'updates':0}
        allocation=reserve('probe4_draft_anchor_v2',caps,B)
        scope={'run_id':'probe4_draft_anchor_v2','night_caps':caps,'implementation_sha256':digest(impl),'CPU_results_sha256':sha(B/'CPU_RESULTS.json'),
          'stage_A_sha256':digest(read(B/'PREPARED_STAGE_A.json')),'templates_sha256':digest(read(B/'PREPARED_TEMPLATES.json')),
          'out':str(B/'real_execution'),'supervision_out':str(B/'real_supervision')}
        dump(B/'EXECUTION_SCOPE.json',scope);dump(B/'REAL_AUTHORIZATION.json',{'approved':True,'kind':'NIGHT_PROBE_WITH_RESERVATION',
          'scope_sha256':digest(scope),'night_authority_sha256':sha(N/'AUTHORIZATION.json'),'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'source':'User bounded overnight authorization; fourth and final model probe','no_training':True})
        print({'status':'ONE_PROBE_RESERVED','started_unix':allocation['started_unix'],'scope_sha256':digest(scope)},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('CPU','REAL'));main(p.parse_args().stage)
