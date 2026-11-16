import ast,os,time,sys
from fm_common import B,ROOT,ASSETS,CAPS,KIND,read,save,sha,digest,verify
def main():
    if sys.argv[1]=='freeze':
        old=B.parent/'finite_menu_training_worker_20261116_v6'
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
        scope={'mode':'REAL','caps':CAPS,'implementation_sha256':digest(imp),'CPU_results_sha256':sha(B/'CPU_RESULTS.json'),'out':str(B/'real_execution'),'supervision_out':str(B/'real_supervision')}
        save(B/'DRAFT_SCOPE.json',scope)
        save(B/'USER_AUTHORIZATION.json',{'approved':True,'kind':KIND,'scope_sha256':digest(scope),'human_message_reference':{'source_thread_id':'01a1d340-7fed-7a21-84ca-544dd438c3f7','instruction':'User approved64 new independent queries, five frozen controls,640 query Executor requests plus necessary support, no training, zero paid APIs; reasonable frozen whole-run budget; failure stops.'}})
        print('AUTHORIZED FROZEN EVAL64',digest(scope))
if __name__=='__main__':main()
