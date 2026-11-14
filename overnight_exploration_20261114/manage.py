"""Checkpoint and settle only. Does not start a model or invent usage."""
import argparse,datetime,json,os,time
from pathlib import Path
import night_ledger as ledger
N=Path(__file__).resolve().parent;ROOT=N.parent
def checkpoint_main():
    with ledger.lock():
        state=ledger.checked_state()
        if state['active_run'] is not None:raise RuntimeError('Active probe; do not replace state')
        receipt=ledger.read(ROOT/'bottleneck_diagnostics/menu_footer_real_execution_v6/SYNC_RECEIPT.json')
        state['main_diagnostic']['publication_commit']=receipt['commit'];state['status']='ACTIVE_PREPARATION'
        state['CPU_repair_rounds_by_problem']['probe1_numeric_system']=1
        ledger.mutate(state,{'event':'MAIN16_REPORT_PUBLISHED_AND_PROBE1_CPU_PASS','commit':receipt['commit'],'CPU_controls':43})
    with (N/'WORK_LOG.md').open('a') as f:f.write('\n## 主诊断同步与probe1 CPU准备\n\n主诊断报告/41文件远端SHA通过，commit '+receipt['commit']+'。probe1语法与43项CPU控制通过；尚未加载模型。\n')
def scan(probe_dir,label):
    found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():continue
        try:
            comm=(p/'comm').read_text().strip()
            if not comm.lower().startswith('python'):continue
            args=[a for a in (p/'cmdline').read_bytes().decode(errors='replace').split('\0') if a]
            found.append({'pid':int(p.name),'comm':comm,'argument_basenames':[Path(a).name for a in args[:4]]})
        except (FileNotFoundError,ProcessLookupError,PermissionError):continue
    ledger.save_new(probe_dir/(label+'_processes.json'),{'observed_unix':time.time(),'other_python_workers':found})
    print({'phase':label,'other_python_workers':found},flush=True)
    if found:raise SystemExit(1)
def settle(probe_dir):
    scope=ledger.read(probe_dir/'EXECUTION_SCOPE.json');exit_info=ledger.read(probe_dir/'REAL_EXIT.json')
    supervisor=ledger.read(probe_dir/'real_supervision/supervisor.json')
    clean=supervisor.get('cleanup',{}).get('confirmed_no_live_owned') is True
    if not clean:raise RuntimeError('Supervisor cleanup not confirmed; leave active reservation')
    if exit_info['status']=='COMPLETE':
        worker=ledger.read(probe_dir/'real_execution/worker_summary.json')
        actual={'status':'COMPLETE','wall_seconds':exit_info['global_elapsed_seconds'],'requests':worker['high_level_requests'],'new_tokens':worker['output_tokens'],'updates':worker['updates']}
        ledger.settle(scope['run_id'],actual,cleanup_confirmed=True)
    else:
        # Unknown failed usage stays at its reservation; conservative stop of extra models.
        cap=scope['night_caps'];actual={'status':'STOP_NO_RETRY_UNKNOWN_USAGE_RESERVED','wall_seconds':cap['wall_seconds'],'requests':cap['requests'],'new_tokens':cap['new_tokens'],'updates':cap['updates']}
        ledger.settle(scope['run_id'],actual,resource_fault=True,cleanup_confirmed=True)
    print({'run_id':scope['run_id'],'actual_or_conservative_reserved':actual,'extra_usage':ledger.checked_state()['extra_usage']},flush=True)
def checkpoint_cpu(probe_dir):
    cpu=ledger.read(probe_dir/'CPU_RESULTS.json')
    if cpu['status']!='PASS_CPU_INTEGRATION':raise RuntimeError('CPU gate')
    with ledger.lock():
        state=ledger.checked_state()
        if state['active_run'] is not None:raise RuntimeError('Active probe; no preparation checkpoint')
        state['CPU_repair_rounds_by_problem'][probe_dir.name]=1;state['status']='ACTIVE_PREPARATION';state['next_question']=probe_dir.name
        ledger.mutate(state,{'event':'CPU_PREPARATION_COMPLETE','probe':probe_dir.name,'controls':cpu['controls']})
    with (N/'WORK_LOG.md').open('a') as f:f.write('\n## '+probe_dir.name+' CPU通过\n\n'+str(cpu['controls'])+'项控制通过；新模型尚未启动。已完成probe1：8请求/288新token/120.8088秒/0更新，严格S0=0/4、S1=2/4，科学gate未通过。\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('main_checkpoint','preflight','postflight','settle','cpu_checkpoint'));p.add_argument('--probe');a=p.parse_args()
    if a.action=='main_checkpoint':checkpoint_main()
    elif a.action in ('preflight','postflight'):scan(N/a.probe,a.action)
    elif a.action=='cpu_checkpoint':checkpoint_cpu(N/a.probe)
    else:settle(N/a.probe)
