"""Freeze source/data before CPU; bind one approved REAL attempt after CPU."""
import argparse,ast,time,datetime
from utility_common import B,ROOT,N,CAPS,MODEL_SCOPE,read,sha,dump,digest,verify
def main(stage):
    if stage=='CPU':
        pins=dict(read(ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v5/IMPLEMENTATION.json')['source_sha256'])
        for p in B.glob('*.py'):ast.parse(p.read_text());pins[str(p.relative_to(ROOT))]=sha(p)
        paths=[B/n for n in ('PROTOCOL.md','CPU_REPAIR.md','DATA.json','GOLD.json','DATA_SOURCE.json','EXCLUSION_AUDIT.json')]
        paths += [N/'night_trace.py',MODEL_SCOPE,ROOT/'discussion_docs/research_plan_20261115_v1/_build/build_doc.py',ROOT/'discussion_docs/research_plan_20261115_v1/Harness_RSI_Research_Plan_20261115.docx']
        for p in paths:pins[str(p.relative_to(ROOT))]=sha(p)
        for p,h in pins.items():
            if sha(ROOT/p)!=h:raise RuntimeError('Pinned source changed '+p)
        dump(B/'IMPLEMENTATION.json',{'source_sha256':pins,'CPU_wall_seconds':120,'CPU_RSS_MiB':256,'CPU_version':2,'caps':CAPS})
        dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'note':'REAL requires CPU pass and user scope binding'})
        print({'status':'SYNTAX_PASS_FROZEN','source_pins':len(pins),'new_python_files':len(list(B.glob('*.py')))},flush=True)
    else:
        impl=verify();cpu=read(B/'CPU_RESULTS.json')
        if cpu['status']!='PASS_CPU_INTEGRATION' or cpu['implementation_sha256']!=digest(impl):raise RuntimeError('CPU gate')
        start=time.time();scope={'run_id':'newtask_utility_20261115_v2','started_unix':start,'caps':CAPS,'implementation_sha256':digest(impl),
          'CPU_results_sha256':sha(B/'CPU_RESULTS.json'),'data_sha256':sha(B/'DATA.json'),'out':str(B/'real_execution'),'supervision_out':str(B/'real_supervision')}
        dump(B/'EXECUTION_SCOPE.json',scope);dump(B/'REAL_AUTHORIZATION.json',{'approved':True,'kind':'USER_NEW_TASK_PILOT_20261115','scope_sha256':digest(scope),
          'source_thread_id':'01a1d340-7fed-7a21-84ca-544dd438c3f7','user_verbatim':'把这份计划同步给主聊天，让他先按这个预算完成独立新题上的零更新验证，训练数值检查单独推进，完成后汇报结果，暂时不要启动正式训练。',
          'scope':'A:8support16query, max200calls/55808newtokens/1load/90min/0updates; B separately CPU only',
          'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        dump(B/'RUN_STATE.json',{'status':'RESERVED_ADMISSION_STARTED','started_unix':start,'caps':CAPS,'attempts':1,'retries':0})
        print({'status':'ONE_ATTEMPT_RESERVED','started_unix':start,'caps':CAPS},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('CPU','REAL'));main(p.parse_args().stage)
