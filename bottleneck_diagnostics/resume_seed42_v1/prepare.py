"""Prepare a separate authorized run; preserve the original frozen package."""
import difflib
import json
from pathlib import Path
from bottleneck_diagnostics.contract import ROOT, PLAN, load_plan, sha

BASE = Path(__file__).resolve().parent
RUN_ID = 'bottleneck_resume_seed42_v1_20261113'
NATIVE = '/home/lxy/harness-rsi-load-probe-v1/model'
plan = load_plan()
original = (ROOT/'bottleneck_diagnostics/runtime.py').read_text()
changes = {
    'from .contract import ROOT': 'from bottleneck_diagnostics.contract import ROOT',
    'from .contract import ORDER, PLAN, REVISION, RUN_ID, new_output, sha': 'from bottleneck_diagnostics.contract import ORDER, PLAN, REVISION, new_output, sha\nRUN_ID = '+repr(RUN_ID),
    'from .objectives import STATES, TARGETS, analytic_gradient, objective, summarize': 'from bottleneck_diagnostics.objectives import STATES, TARGETS, analytic_gradient, objective, summarize',
    'original.init_model("Qwen/Qwen3-1.7B", 8, REVISION)': 'original.init_model('+repr(NATIVE)+', 8, None)',
}
adapted = original
for old, new in changes.items():
    assert adapted.count(old) == 1
    adapted = adapted.replace(old, new)
compile(adapted, 'runtime.py', 'exec')
with (BASE/'runtime.py').open('x') as f: f.write(adapted)
with (BASE/'runtime.diff').open('x') as f:
    f.writelines(difflib.unified_diff(original.splitlines(True), adapted.splitlines(True), fromfile='original/runtime.py', tofile='resume/runtime.py'))
assert not (ROOT/'bottleneck_diagnostics/runs'/RUN_ID).exists()
assert not (BASE/'execution').exists()
for p in BASE.glob('*.py'): compile(p.read_text(), str(p), 'exec')
sources = {str(p.relative_to(ROOT)):sha(p) for p in BASE.glob('*.py')}
sources['bottleneck_diagnostics/resource_load_v1/controller.py'] = sha(ROOT/'bottleneck_diagnostics/resource_load_v1/controller.py')
record = {
    'approved': True,
    'human_message_reference': 'Current explicit user request: 现在可以恢复之前批准的小规模正对照诊断：同一1.7B、仅seed 42，监督与精确收益各48次主更新、各1次gate，最多98次更新、30分钟上限。先重新检查内存准入，失败就停止，保留旧数据，保存日志并同步GitHub，不扩大规模。',
    'original_contract_sha256':sha(PLAN), 'run_id':RUN_ID, 'seed':42,
    'max_total_updates':98, 'wall_timeout_seconds':1800, 'max_model_loads':1,
    'admission_headroom_gib':12, 'stop_headroom_gib':2, 'no_retry':True,
    'run_order':plan['run_order'], 'native_model_path':NATIVE,
    'source_sha256':sources,
    'adaptation': 'Only import qualification, exclusive run ID, and verified identical native model path; original training loop and objectives unchanged.',
    'original_cpu_gate_sha256':plan['cpu_gate_sha256'],
}
with (BASE/'AUTHORIZATION.json').open('x') as f: json.dump(record,f,indent=2,ensure_ascii=False)
print(json.dumps({'status':'PASS_PREPARATION_NO_GPU','run_id':RUN_ID,'authorization_sha256':sha(BASE/'AUTHORIZATION.json'),'training_loop_unchanged':True}))
