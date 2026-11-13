"""Freeze an unapproved implementation. Never create a true approval record."""
import json
from pathlib import Path
from bottleneck_diagnostics.resource_load_v1.controller import digest,dump
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
assert not (BASE/'execution').exists()
files=list(BASE.glob('*.py'))+[BASE/'launch.sh',
    ROOT/'bottleneck_diagnostics/resource_load_v1/controller.py',
    ROOT/'bottleneck_diagnostics/resource_load_v1/host_snapshot.ps1',
    ROOT/'harness_rsi_4060_smoke.py',ROOT/'bottleneck_diagnostics/objectives.py']
for p in files:
    if p.suffix=='.py':compile(p.read_text(),str(p),'exec')
inputs=[ROOT/'bottleneck_diagnostics/gradient_mismatch_cpu_v1/PATH_REVIEW.md',
    ROOT/'bottleneck_diagnostics/backward_scaling_cpu_v1/RESULTS.json',
    ROOT/'bottleneck_diagnostics/backward_scaling_cpu_v1/check_paths.py',
    ROOT/'bottleneck_diagnostics/resource_load_v1/PLAN.json',
    ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/EXACT_J/probe16/before.pt',
    ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/EXACT_J/curve.jsonl']
assert digest(inputs[0])=='44ee1dd31d46e7aad53817642968c1ca1d4d327f0f030bc9c24f47e52c59aeb7'
dump(BASE/'MANIFEST.json',{'status':'IMPLEMENTED_PENDING_REVIEW_NOT_EXECUTED','approved':False,
    'max_model_loads':1,'max_checkpoint_installs':1,'seed':42,'max_model_forwards':24,
    'max_model_backwards':17,'max_logit_derivatives':1,'max_optimizer_updates':0,
    'max_input_tokens':1764,'timeout_seconds':600,'cleanup_only_seconds':10,
    'admission_headroom_gib':12,'stop_headroom_gib':2,'max_extra_cpu_bytes':512*1024**2,
    'max_saved_gradient_bytes':256*1024**2,'max_new_artifact_bytes':512*1024**2,
    'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in files},
    'input_sha256':{str(p.relative_to(ROOT)):digest(p) for p in inputs}})
dump(BASE/'DENIED_TEST_ONLY.json',{'approved':False,'scope':'backward_scaling_probe_v1',
    'manifest_sha256':digest(BASE/'MANIFEST.json'),'human_message_reference':'Negative CPU test only; not authorization'})
print('Prepared manifest; no model/GPU execution')
