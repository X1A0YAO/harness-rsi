"""Bind the user's approved design to implementation and passed CPU results."""
import argparse,datetime
from probe_common import B,ROOT,DESIGN_SHA,read,sha,digest,dump,verify_implementation

FILES=('probe_common.py','probe_prompts.py','probe_engine.py','probe_runtime.py','probe_worker.py','probe_launch.py','cpu_integration.py','freeze_execution.py')
QUOTE='批准按这份方案执行最小零更新诊断：同一1.7B、seed42，最多16个模型请求、15分钟，0次更新。先完成新worker实现和CPU集成检查，再检查内存准入；失败即停、不重试，保留旧数据，保存完整日志和报告并同步GitHub，不扩大规模。'
def main(stage):
    if stage=='implementation':
        design=read(B/'PROPOSED_SCOPE.json')
        if digest(design)!=DESIGN_SHA:raise RuntimeError('Approved design changed')
        for p,h in design['source_sha256'].items():
            if sha(ROOT/p)!=h:raise RuntimeError('Historical source changed: '+p)
        dump(B/'IMPLEMENTATION.json',{'design_sha256':DESIGN_SHA,'source_sha256':{str((B/n).relative_to(ROOT)):sha(B/n) for n in FILES},
          'CPU_check_budget':{'wall_seconds':300,'model_loads':0,'GPU_calls':0,'tokenizer_loads':1,'scripted_requests':16,
            'scripted_forward_cap':1024,'real_host_queries':0,'paid_API_calls':0},'no_REAL_attempt_created':True})
    else:
        design,impl=verify_implementation();cpu=read(B/'CPU_INTEGRATION_RESULTS.json')
        if cpu['status']!='PASS_CPU_INTEGRATION' or cpu['implementation_sha256']!=digest(impl):raise RuntimeError('CPU gate failed')
        scope={'schema_version':1,'run_id':'format-proposer-20261114-v1','design_sha256':DESIGN_SHA,
          'implementation_sha256':digest(impl),'CPU_results_sha256':sha(B/'CPU_INTEGRATION_RESULTS.json'),
          'caps':design['caps'],'out':str(B/'real_execution_20261114'),'supervision_out':str(B/'real_supervision_20261114')}
        dump(B/'EXECUTION_SCOPE.json',scope)
        dump(B/'REAL_AUTHORIZATION.json',{'approved':True,'kind':'USER_EXPLICIT_NEW_GPU_SCOPE','scope_sha256':digest(scope),
          'approved_design_sha256':DESIGN_SHA,'implementation_sha256':digest(impl),'user_verbatim':QUOTE,
          'source':'Direct user message in main thread 01a1cfe8-866b-7773-b814-d9c41844aa1e',
          'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'no_original_run_retry_or_additional_experiment_authorised':True})
        print({'execution_scope_sha256':digest(scope),'CPU_controls':cpu['controls'],'REAL_not_started':True})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('implementation','execution'));main(p.parse_args().stage)
