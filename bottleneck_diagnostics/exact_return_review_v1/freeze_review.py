"""Record an unapproved review manifest, without model or GPU operations."""
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
run=ROOT/'bottleneck_diagnostics/runs/bottleneck_resume_seed42_v1_20261113/EXACT_J_main'
summary=json.loads((run/'summary.json').read_text())
manifest={
    'status':'PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED', 'approved':False,
    'purpose':'Single fixed Exact-J48 endpoint margin-gradient geometry; no parameter update',
    'seed':42,'model':'Qwen/Qwen3-1.7B','revision':'70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
    'adapter_path':str((run/'adapter').relative_to(ROOT)),
    'expected_adapter_parameter_hash':summary['final_adapter_hash'],
    'max_model_loads':1,'max_saved_adapter_loads':1,'max_endpoints':1,
    'max_no_grad_forward_pairs':8,'max_grad_forward_pairs':8,'max_model_forward_pairs':16,
    'expected_input_tokens':1176,'max_model_backward_calls':8,
    'max_optimizer_creations':0,'max_optimizer_updates':0,'max_parameter_perturbations':0,
    'max_evaluator_calls':0,'paid_api_calls':0,'cpu_weight_vectors':['J','negative_CE','J_without_bonus','J_without_extra_q'],
    'timeout_seconds':600,'cleanup_grace_seconds':10,'admission_headroom_gib':12,'stop_headroom_gib':2,
    'probability_max_abs_tolerance':1e-5,'J_abs_tolerance':1e-5,'response_cosine_sign_band':1e-3,
    'expected_trainable_parameters':1605632,'max_saved_gradient_mib':64,'max_extra_cpu_working_mib':256,
    'no_automatic_retry':True,
    'review_sha256':{p.name:sha(p) for p in sorted(BASE.iterdir()) if p.is_file()},
    'source_snapshot_sha256':{str(p.relative_to(ROOT)):sha(p) for p in
        [run/'summary.json',run/'adapter/adapter_model.safetensors',run/'adapter/adapter_config.json',
         ROOT/'bottleneck_diagnostics/resume_seed42_v1/analysis/AUDIT.json',
         ROOT/'bottleneck_diagnostics/resource_load_v1/PLAN.json',ROOT/'bottleneck_diagnostics/objectives.py']},
    'this_turn':{'operation':'saved-log arithmetic and proposal only','model_loads':0,'model_forwards':0,'model_backwards':0,'optimizer_updates':0}
}
with (BASE/'PLAN.json').open('x') as f: json.dump(manifest,f,indent=2)
assert manifest['max_model_forward_pairs']==manifest['max_no_grad_forward_pairs']+manifest['max_grad_forward_pairs']==16
assert manifest['max_optimizer_updates']==0 and manifest['approved'] is False
print(json.dumps({'status':manifest['status'],'plan_sha256':sha(BASE/'PLAN.json'),'saved_file_count':len(manifest['review_sha256'])},indent=2))
