"""Freeze data/code, then authorize one explicitly approved attempt after CPU."""
import ast,argparse,time,datetime
from cover_common import B,ROOT,PREVIOUS,MODEL_SCOPE,CAPS,read,sha,digest,dump,verify,prepare_data
def main(stage):
    if stage=='CPU':
        for p in B.glob('*.py'):ast.parse(p.read_text())
        prepare_data();pins=dict(read(PREVIOUS/'IMPLEMENTATION.json')['source_sha256'])
        for p in B.glob('*.py'):pins[str(p.relative_to(ROOT))]=sha(p)
        extra=[B/n for n in ('PROTOCOL.md','DATA.json','GOLD.json','SCHEDULE.json','DATA_SOURCE.json')]
        extra += [PREVIOUS/n for n in ('DATA.json','GOLD.json','PREPARED_TEMPLATES.json','real_execution/flow/CANDIDATES.json','real_execution/flow/selection.json')]
        extra += [ROOT/'paper/route_update_20261115/NEXT_DIAGNOSTIC_REVIEW.md',MODEL_SCOPE]
        for p in extra:pins[str(p.relative_to(ROOT))]=sha(p)
        for p,h in pins.items():
            if sha(ROOT/p)!=h:raise RuntimeError('Source changed '+p)
        dump(B/'IMPLEMENTATION.json',{'source_sha256':pins,'caps':CAPS,'CPU_seconds':120,'CPU_RSS_MiB':256,'attempt_version':1})
        dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'note':'No REAL before CPU pass and binding'})
        print({'status':'SYNTAX_PASS_DATA_CODE_FROZEN','new_python_files':len(list(B.glob('*.py'))),'source_pins':len(pins)},flush=True)
    else:
        impl=verify();cpu=read(B/'CPU_RESULTS.json')
        if cpu['status']!='PASS_CPU_INTEGRATION' or cpu['implementation_sha256']!=digest(impl):raise RuntimeError('CPU gate')
        start=time.time();scope={'run_id':B.name,'started_unix':start,'caps':CAPS,'implementation_sha256':digest(impl),'CPU_results_sha256':sha(B/'CPU_RESULTS.json'),
          'out':str(B/'real_execution'),'supervision_out':str(B/'real_supervision')}
        dump(B/'EXECUTION_SCOPE.json',scope);dump(B/'REAL_AUTHORIZATION.json',{'approved':True,'kind':'USER_FOUR_TASK_NINE_CONFIG_COVERAGE','scope_sha256':digest(scope),
          'user_verbatim':'批准执行4道开发题×9种配置的零更新覆盖诊断：最多72个Executor请求、一次模型加载、45分钟，0次更新。先完成CPU检查和内存准入，失败即停、不重试，保留旧数据，保存完整日志和报告并同步GitHub。暂不训练，B线GPU数值检查另行审核。',
          'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'B_GPU_not_authorized':True})
        dump(B/'RUN_STATE_INITIAL.json',{'status':'ONE_ATTEMPT_RESERVED_ADMISSION_STARTED','started_unix':start,'caps':CAPS,'retries':0})
        print({'status':'ONE_ATTEMPT_RESERVED','started_unix':start,'caps':CAPS},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('CPU','REAL'));main(p.parse_args().stage)
