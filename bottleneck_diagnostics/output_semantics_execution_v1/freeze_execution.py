"""Bind explicit approval to unchanged interface design and tested implementation."""
import argparse,datetime
from interface_common import B,ROOT,DESIGN,OLD,DESIGN_SHA,read,sha,digest,dump,verify
FILES=('interface_common.py','interface_runtime.py','interface_engine.py','interface_worker.py','interface_launch.py','cpu_integration.py','freeze_execution.py')
QUOTE='批准按这份方案执行最小零更新诊断：同一1.7B、seed42，最多16个请求、15分钟，每次最多64个新token，0次更新。先完成新worker和CPU集成检查，再检查内存准入；失败即停、不重试，保留旧数据，保存完整日志和报告并同步GitHub，不扩大规模。'
def main(stage):
    if stage=='implementation':
        design=read(DESIGN/'PENDING_SCOPE.json')
        if digest(design)!=DESIGN_SHA:raise RuntimeError('Approved design changed')
        old=read(OLD/'IMPLEMENTATION.json')
        if digest(old)!='fff4873458002f168ec4e026075c6eff97fc0e27315f8c266855ae679b880b95':raise RuntimeError('Reused implementation identity')
        pins={**read(OLD/'PROPOSED_SCOPE.json')['source_sha256'],**old['source_sha256'],**design['source_sha256']}
        for n in FILES:pins[str((B/n).relative_to(ROOT))]=sha(B/n)
        pins[str((DESIGN/'PENDING_SCOPE.json').relative_to(ROOT))]=sha(DESIGN/'PENDING_SCOPE.json')
        pins[str((DESIGN/'REVIEW.md').relative_to(ROOT))]=sha(DESIGN/'REVIEW.md')
        for p,h in pins.items():
            if sha(ROOT/p)!=h:raise RuntimeError('Source changed: '+p)
        dump(B/'IMPLEMENTATION.json',{'design_sha256':DESIGN_SHA,'source_sha256':pins,
          'CPU_budget':{'wall_seconds':120,'cleanup_seconds':5,'tokenizer_loads':1,'model_loads':0,'GPU_calls':0,'real_host_queries':0,'paid_API_calls':0}})
        dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'note':'Default denied. REAL authorization is generated only after CPU pass.'})
    else:
        design,impl=verify();cpu=read(B/'CPU_RESULTS.json')
        if cpu['status']!='PASS_CPU_INTEGRATION' or cpu['implementation_sha256']!=digest(impl):raise RuntimeError('CPU gate')
        scope={'run_id':'output-semantics-20261114-v1','design_sha256':DESIGN_SHA,'implementation_sha256':digest(impl),
          'CPU_results_sha256':sha(B/'CPU_RESULTS.json'),'caps':design['caps'],'out':str(B/'real_execution'),'supervision_out':str(B/'real_supervision')}
        dump(B/'EXECUTION_SCOPE.json',scope)
        dump(B/'REAL_AUTHORIZATION.json',{'approved':True,'kind':'USER_EXPLICIT_NEW_GPU_SCOPE','scope_sha256':digest(scope),
          'user_verbatim':QUOTE,'approved_design_sha256':DESIGN_SHA,'implementation_sha256':digest(impl),
          'source':'Direct user message in main thread 01a1cfe8-866b-7773-b814-d9c41844aa1e',
          'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'no_old_run_retry_or_further_experiment':True})
        print({'scope_sha256':digest(scope),'CPU_controls':cpu['controls'],'REAL_not_started':True})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('implementation','execution'));main(p.parse_args().stage)
