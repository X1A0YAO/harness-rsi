"""Freeze CPU sources first; reserve this probe only after CPU pass, no model loading."""
import argparse,ast,datetime,sys
from numeric_common import B,N,ROOT,OLD,MODEL_SCOPE,read,sha,digest,dump,verify
def main(stage):
    if stage=='CPU':
        old=read(ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v5/IMPLEMENTATION.json');pins=dict(old['source_sha256'])
        for p in B.glob('*.py'):ast.parse(p.read_text());pins[str(p.relative_to(ROOT))]=sha(p)
        for p in (B/'PLAN.md',N/'AUTHORIZATION.json',N/'night_ledger.py',N/'night_trace.py',MODEL_SCOPE,
          OLD/'real_execution/prepared_requests.json',OLD/'real_execution/full_prompts.json'):
            if p.suffix=='.py':ast.parse(p.read_text())
            pins[str(p.relative_to(ROOT))]=sha(p)
        for i in (1,3,5,7):
            p=OLD/f'real_execution/flow/response_{i:02d}.json';pins[str(p.relative_to(ROOT))]=sha(p)
        previous=N/'probe1_numeric_system_v1'
        for name in ('IMPLEMENTATION.json','CPU_RESULTS.json','ANALYSIS.json','REAL_EXIT.json','real_execution/prepared_requests.json','real_execution/worker_summary.json'):
            p=previous/name;pins[str(p.relative_to(ROOT))]=sha(p)
        for i in (1,2,5,6):
            p=previous/f'real_execution/flow/response_{i:02d}.json';pins[str(p.relative_to(ROOT))]=sha(p)
        parent=N/'probe2_numeric_fewshot_v1'
        for name in ('IMPLEMENTATION.json','CPU_RESULTS.json','ANALYSIS.json','REAL_EXIT.json','real_execution/prepared_requests.json','real_execution/worker_summary.json'):
            p=parent/name;pins[str(p.relative_to(ROOT))]=sha(p)
        for i in (1,2,5,6):
            p=parent/f'real_execution/flow/response_{i:02d}.json';pins[str(p.relative_to(ROOT))]=sha(p)
        for p,h in pins.items():
            if sha(ROOT/p)!=h:raise RuntimeError('Source changed: '+p)
        dump(B/'IMPLEMENTATION.json',{'source_sha256':pins,'scope':'Eight review-operation calls; independent probe3',
          'night_authority_sha256':sha(N/'AUTHORIZATION.json'),'CPU_wall_seconds':120,'CPU_repair_round':1})
        dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'note':'No REAL reservation until CPU pass'})
        print({'status':'SYNTAX_PASS_CPU_FROZEN','source_pins':len(pins)},flush=True)
    else:
        impl=verify();cpu=read(B/'CPU_RESULTS.json')
        if cpu['status']!='PASS_CPU_INTEGRATION' or cpu['implementation_sha256']!=digest(impl):raise RuntimeError('CPU gate')
        sys.path.insert(0,str(N));from night_ledger import reserve
        caps={'wall_seconds':900,'requests':8,'new_tokens':512,'updates':0}
        allocation=reserve('probe3_review_operation_v1',caps,B)
        scope={'run_id':'probe3_review_operation_v1','night_caps':caps,'implementation_sha256':digest(impl),'CPU_results_sha256':sha(B/'CPU_RESULTS.json'),
          'requests_sha256':digest(read(B/'PREPARED_REQUESTS.json')),'out':str(B/'real_execution'),'supervision_out':str(B/'real_supervision')}
        dump(B/'EXECUTION_SCOPE.json',scope);dump(B/'REAL_AUTHORIZATION.json',{'approved':True,'kind':'NIGHT_PROBE_WITH_RESERVATION',
          'scope_sha256':digest(scope),'night_authority_sha256':sha(N/'AUTHORIZATION.json'),'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'source':'User overnight authorization delivered by side chat01a1d340-7fed-7a21-84ca-544dd438c3f7','no_training':True})
        print({'status':'ONE_PROBE_RESERVED','started_unix':allocation['started_unix'],'scope_sha256':digest(scope)},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('CPU','REAL'));main(p.parse_args().stage)
