"""Freeze the multi-seed design. Stdlib only, no model or training operations."""
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
parent=BASE.parent
old=json.loads((parent/'PLAN.json').read_text())
assert old['approved'] is False
assert all(sha(parent/n)==h for n,h in old['review_sha256'].items())
seeds=[42,43,44]
keys=['max_optimizer_updates','max_model_loads','max_real_optimizer_creations','max_training_pair_forwards',
      'max_margin_pair_forwards','max_no_grad_pair_forwards','max_total_pair_forwards','max_full_model_backwards',
      'max_logit_only_derivatives','max_input_tokens','max_toy_monitor_reward_enumerations','max_cpu_history_maps']
per={k:old[k] for k in keys}
totals={k:3*v for k,v in per.items()}
assert totals['max_optimizer_updates']==3072
assert totals['max_total_pair_forwards']==31032
assert totals['max_full_model_backwards']==3216
assert totals['max_input_tokens']==2280852
assert totals['max_toy_monitor_reward_enumerations']==12624
assert totals['max_cpu_history_maps']==72
assert totals['max_training_pair_forwards']+totals['max_margin_pair_forwards']+totals['max_no_grad_pair_forwards']==31032
plan={
 'status':'DESIGN_ONLY_PENDING_USER_REVIEW','approved':False,'version':2,
 'name':'optimizer_history_round1_multiseed_v2','supersedes_budget_not_additive':str((parent/'PLAN.json').relative_to(ROOT)),
 'user_resource_preference':'多 seed，总计最长 6 小时','preference_is_not_execution_approval':True,
 'seed_order':seeds,'arm_order_per_seed':old['run_order'],'updates_each_arm':512,
 'gate_updates_included_in_main':True,'concurrent_gpu_workers':1,
 'per_seed_limits':per,'global_limits':totals,
 'per_seed_timeout_seconds':7200,'global_timeout_seconds':21600,'cleanup_only_grace_seconds':10,
 'deadline_rule':'min(global_start+21600, seed_start+7200); no transfer of unused seed budget',
 'seed_transition_gate':'Previous seed complete, integrity/budget audit passed, owned process group absent; scientific success is not a transition requirement',
 'stop_entire_sequence_on_execution_failure':True,'automatic_retries':0,
 'diagnostic_pre_update_steps':old['diagnostic_pre_update_steps'],
 'CE_monitor_steps':old['CE_monitor_steps'],'EXACT_J_monitor_steps':old['EXACT_J_monitor_steps'],
 'optimizer':old['optimizer'],'gates':old['gates'],'cpu_history_maps':old['cpu_history_maps'],
 'max_global_diagnostic_checkpoints':18,'max_global_monitor_points':789,
 'admission_headroom_gib':12,'stop_headroom_gib':2,
 'max_new_artifact_bytes_per_seed':2*1024**3,'max_new_artifact_bytes_global':6*1024**3,
 'min_global_initial_free_disk_bytes':16*1024**3,'min_seed_initial_free_disk_bytes':8*1024**3,
 'max_extra_managed_cpu_array_bytes':512*1024**2,'stop_log_reserved_bytes':5*1024**2,
 'initial_adapter_hash_rules':{'42':old['initial_adapter_parameter_hash'],
     '43':'record and freeze newly seeded initialization; require same-seed Exact-J/CE restoration equality',
     '44':'record and freeze newly seeded initialization; require same-seed Exact-J/CE restoration equality'},
 'initial_policy_rule':'all seeds: zero initial LoRA B and complete initial probability max error <=1e-5',
 'counterfactual_model_steps':0,'paid_api_calls':0,'real_harness_calls':0,'new_model_downloads':0,
 'inherited_protocol_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [parent/'PLAN.json',parent/'REVIEW.md',parent/'LOG_SCHEMA.md']},
 'source_evidence_sha256':old['source_evidence_sha256'],
 'review_sha256':{p.name:sha(p) for p in sorted(BASE.iterdir()) if p.is_file()},
 'this_turn':{'budget_arithmetic':'PASS','model_loads':0,'model_forwards':0,'model_backwards':0,'optimizer_updates':0,'GPU_implementation_validated':False}}
with (BASE/'PLAN.json').open('x') as f:json.dump(plan,f,indent=2,ensure_ascii=False)
print(json.dumps({'status':plan['status'],'seeds':seeds,'global_limits':totals,'plan_sha256':sha(BASE/'PLAN.json')},indent=2))
