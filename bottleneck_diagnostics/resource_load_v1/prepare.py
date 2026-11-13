"""Freeze the bounded plan; no Torch, OS changes, or GPU calls."""
import json
from pathlib import Path
from controller import BASE, ROOT, dump, digest

old=json.loads((ROOT/'bottleneck_diagnostics/load_diagnostic_v1/PLAN.json').read_text())
sources=[ROOT/'harness_rsi_4060_smoke.py',ROOT/'bottleneck_diagnostics/objectives.py',
         ROOT/'bottleneck_diagnostics/load_diagnostic_v1/run_load_probe.py']
sources += [BASE/n for n in ('controller.py','worker.py','host_snapshot.ps1','launch.sh','prepare.py','test_cpu.py','REVIEW.md')]
assert all(digest(ROOT/p)==h for p,h in old['sources'].items())
plan={'status':'PREPARED_NOT_GPU_EXECUTED','max_model_loads':1,'max_optimizer_updates':0,
      'max_backward_calls':0,'max_model_forward_pairs':8,'max_monitor_reward_enumerations':16,
      'paid_api_calls':0,'new_cache_copy_bytes':0,'timeout_seconds':600,
      'outer_timeout_seconds':610,'outer_kill_grace_seconds':20,
      'admission_headroom_gib':12,'stop_headroom_gib':2,'monitor_interval_seconds':5,
      'authorization':'paper/AUTHORIZATION_UPDATE_20261113.md; bounded small-scale diagnostic, no OS changes or training',
      'native_path':'/home/lxy/harness-rsi-load-probe-v1/model','versions':old['versions'],'files':old['files'],
      'sources':{str(p.relative_to(ROOT)):digest(p) for p in sources}}
dump(BASE/'PLAN.json',plan)
print(json.dumps({'status':'PLAN_FROZEN','sha256':digest(BASE/'PLAN.json'),'gpu_calls':0}))
