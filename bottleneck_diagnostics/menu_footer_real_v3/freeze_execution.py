"""Explicit user approval bound to the frozen factorial and CPU-passed code."""
import argparse,datetime
from factor_common import B,ROOT,DESIGN,REUSE,DESIGN_SHA,read,sha,digest,dump,verify
FILES=('factor_common.py','factor_worker.py','factor_launch.py','cpu_integration.py','freeze_execution.py','consistency.py')
QUOTE='批准基于修复版恢复16请求的菜单展示×footer一致性诊断：同一1.7B、seed42，每次最多64个新token、15分钟、0次更新。先完成REAL worker的CPU集成检查，再检查内存准入；失败即停、不重试，不放宽解析规则、不回退BASE，保留旧数据，保存完整日志和报告并同步GitHub。'
def main(stage):
    if stage=='implementation':
        design=read(DESIGN/'PENDING_SCOPE.json')
        if digest(design)!=DESIGN_SHA:raise RuntimeError('Approved factorial changed')
        old=read(REUSE/'IMPLEMENTATION.json')
        if digest(old)!='0e3e679b1132aefcd175777ad9b9c9e6e3a47a62991d93995f140462a800ec77':raise RuntimeError('Reused code identity')
        pins={**old['source_sha256'],**design['source_sha256']}
        repair=ROOT/'bottleneck_diagnostics/menu_footer_cpu_repair_v2'
        pins.update(read(repair/'IMPLEMENTATION.json')['source_sha256'])
        if read(repair/'CPU_RESULTS.json')['status']!='PASS_CPU_INTEGRATION':raise RuntimeError('Repair CPU gate')
        for directory in (repair,ROOT/'bottleneck_diagnostics/menu_footer_execution_v1'):
            for p in directory.iterdir():
                if p.is_file():pins[str(p.relative_to(ROOT))]=sha(p)
        for n in FILES:pins[str((B/n).relative_to(ROOT))]=sha(B/n)
        for n in ('PENDING_SCOPE.json','REVIEW.md'):pins[str((DESIGN/n).relative_to(ROOT))]=sha(DESIGN/n)
        for p,h in pins.items():
            if sha(ROOT/p)!=h:raise RuntimeError('Source changed: '+p)
        dump(B/'IMPLEMENTATION.json',{'design_sha256':DESIGN_SHA,'source_sha256':pins,
          'CPU_budget':{'wall_seconds':120,'cleanup_seconds':5,'tokenizer_loads':1,'model_loads':0,'GPU_calls':0,'real_host_queries':0,'paid_API_calls':0,'artifact_bytes':16777216}})
        dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'note':'Default denied; REAL binding generated only after CPU integration pass.'})
    else:
        design,impl=verify();cpu=read(B/'CPU_RESULTS.json')
        if cpu['status']!='PASS_CPU_INTEGRATION' or cpu['implementation_sha256']!=digest(impl):raise RuntimeError('CPU gate')
        scope={'run_id':'menu-footer-20261114-real-v3','design_sha256':DESIGN_SHA,'implementation_sha256':digest(impl),
          'CPU_results_sha256':sha(B/'CPU_RESULTS.json'),'caps':design['caps'],'out':str(B/'real_execution'),'supervision_out':str(B/'real_supervision')}
        dump(B/'EXECUTION_SCOPE.json',scope)
        dump(B/'REAL_AUTHORIZATION.json',{'approved':True,'kind':'USER_EXPLICIT_NEW_GPU_SCOPE','scope_sha256':digest(scope),
          'user_verbatim':QUOTE,'approved_design_sha256':DESIGN_SHA,'implementation_sha256':digest(impl),
          'source':'Direct user message in main thread 01a1cfe8-866b-7773-b814-d9c41844aa1e',
          'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'no_old_run_retry_or_further_experiment':True})
        print({'scope_sha256':digest(scope),'CPU_controls':cpu['controls'],'REAL_not_started':True})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('implementation','execution'));main(p.parse_args().stage)
