import json,time
from pathlib import Path
from bottleneck_diagnostics.resource_load_v1.controller import digest,dump
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
plan=ROOT/'bottleneck_diagnostics/optimizer_history_round1/multiseed_v2/PLAN.json'
assert digest(plan)=='4daf033eaf24c637258227c1a698f5a2ebf919ff514f4da08f54e97de25b081f'
assert not (BASE/'execution').exists()
for f in BASE.glob('*.py'):compile(f.read_text(),str(f),'exec')
files=list(BASE.glob('*.py'))+[BASE/'launch.sh',ROOT/'bottleneck_diagnostics/resource_load_v1/controller.py',ROOT/'bottleneck_diagnostics/resource_load_v1/host_snapshot.ps1',ROOT/'bottleneck_diagnostics/objectives.py',ROOT/'harness_rsi_4060_smoke.py']
dump(BASE/'AUTHORIZATION.json',{'approved':True,'recorded_unix':time.time(),'plan_sha256':digest(plan),
 'human_message_reference':'批准执行六小时多 seed 方案：按 seed 42、43、44 顺序，每个 seed 的 Exact-J 和 CE 各512次更新，总计最多3072次，每个seed最多2小时、全轮最多6小时。先完成实现与CPU检查，再检查内存准入；seed42检查通过后再运行后续seed。失败停止整轮、不重试，保留旧数据，保存完整日志、权重和报告并同步GitHub，不扩大规模、不调用付费API。',
 'source_sha256':{str(f.relative_to(ROOT)):digest(f) for f in files}})
print('Prepared; no experiment started')
