import ast,os,time,sys
from fm_common import B,ROOT,ASSETS,CAPS,KIND,read,save,sha,digest,verify
def main():
    if sys.argv[1]=='freeze':
        old=B.parent/'eval64_frozen_role_cpu_20261116_v2'
        pins=dict(read(old/'IMPLEMENTATION.json')['source_sha256'])
        for p,h in pins.items():assert sha(ROOT/p)==h,p
        for p in list(B.glob('*.py'))+list(ASSETS.glob('*.json'))+[B/'MODEL_SPEC.json',B/'RUN_PLAN.md',B/'ADAPTER_SOURCES.json',B/'DATA_AUDIT.json']:
            if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p))
            pins[p.relative_to(ROOT).as_posix()]=sha(p)
        for s in read(B/'ADAPTER_SOURCES.json').values():pins[s['path']]=s['file_sha256']
        save(B/'IMPLEMENTATION.json',{'source_sha256':pins,'caps':CAPS})
        save(B/'AUTHORIZATION_PENDING.json',{'approved':False,'kind':KIND})
        print('FROZEN',len(pins))
    else:
        imp=verify();assert read(B/'CPU_RESULTS.json')['status']=='PASS_EVAL64_CPU'
        fixed=B.parent/'eval64_frozen_role_cpu_20261116_v2'
        dep=read(fixed/'CPU_RESULTS.json')
        assert dep['status']=='PASS_ACTUAL_PEFT_FROZEN_ROLE_CPU'
        assert sha(B/'frozen_role.py')==dep['frozen_role_source_sha256']
        for name in ('fm_runtime.py','frozen_role.py','deterministic_role.py','fm_roles.py'):
            assert sha(B/name)==sha(fixed/name), name
        scope={'mode':'REAL','caps':CAPS,'implementation_sha256':digest(imp),'CPU_results_sha256':sha(B/'CPU_RESULTS.json'),'out':str(B/'real_execution'),'supervision_out':str(B/'real_supervision')}
        save(B/'DRAFT_SCOPE.json',scope)
        save(B/'USER_AUTHORIZATION.json',{'approved':True,'kind':KIND,'scope_sha256':digest(scope),'human_message_reference':{'source_thread_id':'01a1d340-7fed-7a21-84ca-544dd438c3f7','instruction':'Latest user direction via source thread: first complete64-query evaluation under approved protocol, then design fair RLOO/search comparison only; no expanded training. New attempt uses reviewed actual-dependency CPU freeze repair; failure stops.'}})
        print('AUTHORIZED FROZEN EVAL64',digest(scope))
if __name__=='__main__':main()
