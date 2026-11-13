"""Freeze this separately approved implementation; no model imports."""
import json
from pathlib import Path
import time
from bottleneck_diagnostics.resource_load_v1.controller import digest,dump

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
review=ROOT/'bottleneck_diagnostics/exact_return_review_v1/PLAN.json'
assert digest(review)=='5b776438998e2d21cb707297655d2f47dc588383954b79f574f911dc46b6f23e'
assert not (BASE/'execution').exists() and not (BASE/'launcher.log').exists()
for p in BASE.glob('*.py'): compile(p.read_text(),str(p),'exec')
old=ROOT/'bottleneck_diagnostics/resource_load_v1'
old_audit=json.loads((old/'AUDIT.json').read_text())
assert all(digest(old/p)==h for p,h in old_audit['artifact_sha256'].items())
assert json.loads((old/'CPU_VALIDATION.json').read_text())['status']=='PASS_CPU_SUPERVISION_ONLY'
files=list(BASE.glob('*.py'))+[BASE/'launch.sh',old/'controller.py',old/'host_snapshot.ps1']
dump(BASE/'AUTHORIZATION.json',{
    'approved':True,'recorded_unix':time.time(),'plan_sha256':digest(review),
    'human_message_reference':'批准执行这份最小端点诊断：仅 seed 42，加载一次 Exact-J48，最多16次前向、8次反向求梯度、0次参数更新，10分钟上限。先检查内存准入，严格按方案停止条件执行，失败不重试，保留旧数据，保存完整日志和报告并同步 GitHub。',
    'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in files},
    'supervisor_validation':'Original nine-case CPU supervision validation and artifacts unchanged; reused without edits.',
    'scope':'One worker only; 16 pair forward calls and 8 margin backward calls, no optimizer or parameter update; 600 seconds plus 10-second cleanup.'})
print(json.dumps({'status':'PREPARED_NO_GPU','authorization_sha256':digest(BASE/'AUTHORIZATION.json')}))
