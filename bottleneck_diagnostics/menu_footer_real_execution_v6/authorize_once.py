"""Bind the new user approval to the unchanged CPU-passed v5 worker; no model imports."""
import ast,datetime,json,sys,time,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
WORKER=ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v5'
sys.path.insert(0,str(WORKER))
from factor_common import verify,read,sha,digest,dump,DESIGN_SHA
QUESTION='修复版已通过 55 个文件语法检查和 92 项 CPU 控制，源文件校验未变。是否批准恢复原 16 请求诊断？范围：同一 Qwen3-1.7B、seed42，先重新检查内存准入；最多加载一次模型、16 次请求、每次最多64个新token、15分钟、0次更新。失败停止、不重试，不放宽解析、不回退BASE，保留日志并同步GitHub。'
ANSWER='批准恢复原16请求诊断'
def main():
    ast.parse(Path(__file__).read_text())
    design,impl=verify();cpu=read(WORKER/'CPU_RESULTS.json')
    if digest(impl)!='80538f105cc20e450cd2f26bc139855b15460dcfef6a8c1a2e11d8e15113d701':raise RuntimeError('Approved implementation identity')
    if cpu['status']!='PASS_CPU_INTEGRATION' or cpu['controls']!=92 or cpu['implementation_sha256']!=digest(impl):raise RuntimeError('CPU gate')
    if sha(WORKER/'SYNTAX_RESULTS.json')!=impl['syntax_results_sha256']:raise RuntimeError('Syntax identity')
    for name in ('REAL_AUTHORIZATION.json','EXECUTION_SCOPE.json','REAL_ATTEMPT.json','RUN_START.json','real_execution','real_supervision'):
        if (WORKER/name).exists():raise RuntimeError('Existing REAL namespace; no overwrite/retry')
    old_files={str(p.relative_to(ROOT)):sha(p) for p in WORKER.rglob('*') if p.is_file()}
    dump(HERE/'PRE_EXECUTION_PRESERVATION.json',{'worker_existing_files_sha256':old_files,'implementation_sha256':digest(impl),
      'design_sha256':DESIGN_SHA,'CPU_results_sha256':sha(WORKER/'CPU_RESULTS.json'),'source_pins_checked':len(impl['source_sha256']),
      'approval_helper_sha256':sha(Path(__file__)),'no_recheck_CPU_run_or_model_load':True})
    scope={'run_id':'menu-footer-20261114-real-v6','design_sha256':DESIGN_SHA,'implementation_sha256':digest(impl),
      'CPU_results_sha256':sha(WORKER/'CPU_RESULTS.json'),'caps':design['caps'],
      'out':str(WORKER/'real_execution'),'supervision_out':str(WORKER/'real_supervision')}
    auth={'approved':True,'kind':'USER_EXPLICIT_NEW_GPU_SCOPE','scope_sha256':digest(scope),
      'user_verbatim':ANSWER,'approved_question':QUESTION,'question_item_id':'request_user_input_async/call_82e085329466465c8db6dfc5336dd1e0/0',
      'approved_design_sha256':DESIGN_SHA,'implementation_sha256':digest(impl),
      'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'old_failed_runs_not_retried':True,
      'approval_report_commit':'921bc3ebd29ccfe5ee894381c17f20b35b132489','no_training_or_next_stage_authorized':True}
    dump(WORKER/'EXECUTION_SCOPE.json',scope);dump(WORKER/'REAL_AUTHORIZATION.json',auth)
    dump(HERE/'APPROVAL_BINDING.json',{'scope':scope,'authorization':auth,'scope_sha256':digest(scope)})
    start=time.time()
    dump(WORKER/'RUN_START.json',{'started_unix':start,'started_utc':datetime.datetime.fromtimestamp(start,datetime.timezone.utc).isoformat(),
      'wall_seconds':900,'inside_finalization_reserve_seconds':15,'cleanup_seconds':10,'budget_includes_memory_admission':True})
    print({'status':'CPU_IDENTITY_PASS_AUTHORIZED_ONE_REAL_ATTEMPT','source_pins':len(impl['source_sha256']),
      'preserved_files':len(old_files),'CPU_controls':92,'scope_sha256':digest(scope),'started_unix':start},flush=True)
if __name__=='__main__':main()
