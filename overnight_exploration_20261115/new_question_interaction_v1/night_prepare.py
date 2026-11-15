"""Freeze a new zero-update probe and bind the standing bounded exploration authority."""
import argparse,ast,datetime,time
from night_common import B,ROOT,MODEL_SCOPE,CAPS,read,sha,dump,digest,verify
def main(stage):
 if stage=='freeze':
  pins=dict(read(ROOT/'bottleneck_diagnostics/config_coverage_20261115_v1/IMPLEMENTATION.json')['source_sha256'])
  for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p));pins[str(p.relative_to(ROOT))]=sha(p)
  paths=[B/n for n in ('PLAN.md','DATA.json','GOLD.json','DATA_SOURCE.json','SCHEDULE.json','PREPARED_TEMPLATES.json')]
  paths += [MODEL_SCOPE,B.parent/'BOUNDS.json']
  for p in paths:pins[str(p.relative_to(ROOT))]=sha(p)
  for p,h in pins.items():
   if sha(ROOT/p)!=h:raise RuntimeError('Source changed '+p)
  dump(B/'IMPLEMENTATION.json',{'source_sha256':pins,'caps':CAPS,'CPU_seconds':120,'CPU_RSS_MiB':256,
    'max_model_loads':1,'max_backwards':0,'max_updates':0,'no_adapters':True})
  dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'kind':'USER_SIDE_CHAT_BOUNDED_ZERO_UPDATE_20261115'})
  print({'status':'FROZEN_BEFORE_MODEL_WORK','sources':len(pins)})
 else:
  impl=verify();cpu=read(B/'CPU_RESULTS.json')
  if cpu['status']!='PASS_NIGHT_ENGINE_WORKER_CPU' or cpu['implementation_sha256']!=digest(impl):raise RuntimeError('CPU gate')
  if any((B/p).exists() for p in ('REAL_ATTEMPT.json','REAL_AUTHORIZATION.json','real_execution','real_supervision')):raise RuntimeError('Prior attempt; no retry')
  now=time.time()
  if now>=datetime.datetime(2026,11,16,7,30,tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp():raise RuntimeError('Too late for bounded30min before08:00 closeout')
  scope={'mode':'REAL','started_unix':now,'caps':CAPS,'implementation_sha256':digest(impl),'CPU_results_sha256':sha(B/'CPU_RESULTS.json'),
    'out':str(B/'real_execution'),'supervision_out':str(B/'real_supervision'),'model_loads_max':1,'backwards_max':0,'adapters_allowed':False}
  dump(B/'EXECUTION_SCOPE.json',scope)
  dump(B/'REAL_AUTHORIZATION.json',{'approved':True,'kind':'USER_SIDE_CHAT_BOUNDED_ZERO_UPDATE_20261115','scope_sha256':digest(scope),
    'source_thread_id':'01a1d340-7fed-7a21-84ca-544dd438c3f7','forwarded_at_Asia_Shanghai':'2026-11-15T22:51:00+08:00',
    'source_user_instruction':'暂且以此为基础继续，先让主会话自己探索，明天早上我来验收；暂不启动新的训练、不预设S-CLOO更好、不调用付费API',
    'delegated_execution_boundary':'Necessary small zero-update probes permitted; total1load/64requests/30min;0backwards/updates/newadapters; failure stops without retry',
    'numeric_caps_are_conservative_side_chat_arrangement_not_user_verbatim':True,'B_GPU_and_training_not_authorized':True})
  print({'status':'ONE_BOUNDED_ZERO_UPDATE_ATTEMPT_RESERVED','started_unix':now,'requests_max':64})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('freeze','authorize'));main(p.parse_args().stage)
