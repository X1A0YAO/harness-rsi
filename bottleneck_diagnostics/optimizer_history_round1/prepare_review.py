"""Freeze a design-only budget. No Torch import, model loading or training."""
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

steps=512
probes=[0,16,48,128,255,511]
ce_mon=sorted(set(range(0,steps+1,4))|{1})
j_mon=sorted(set(ce_mon)|{t+1 for t in probes})
assert len(ce_mon)==130 and len(j_mon)==133
train=2*steps*8
extra=len(probes)*8
monitor=(len(ce_mon)+len(j_mon))*8
assert train==8192 and extra==48 and monitor==2104
assert train+extra+monitor==10344
assert 2*steps+extra==1072
assert (2*steps+len(probes)+len(ce_mon)+len(j_mon))*588==760284
assert (len(ce_mon)+len(j_mon))*16==4208
sources=[ROOT/'bottleneck_diagnostics/endpoint_geometry_v1/REPORT.md',
         ROOT/'bottleneck_diagnostics/endpoint_geometry_v1/execution/result.json',
         ROOT/'bottleneck_diagnostics/resume_seed42_v1/runtime.py',
         ROOT/'bottleneck_diagnostics/runs/bottleneck_resume_seed42_v1_20261113/EXACT_J_main/config.json']
plan={
    'status':'DESIGN_ONLY_PENDING_USER_REVIEW','approved':False,
    'name':'optimizer_history_round1','resource_assumption':'Draft default: one seed, up to two hours; not approval to execute.',
    'seed':42,'run_order':['EXACT_J','CE'],'updates_each':steps,'max_optimizer_updates':1024,
    'gate_updates_included_in_main':True,'max_model_loads':1,'max_real_optimizer_creations':2,
    'diagnostic_arm':'EXACT_J','diagnostic_pre_update_steps':probes,
    'diagnostic_next_updates':[t+1 for t in probes],'CE_monitor_steps':ce_mon,'EXACT_J_monitor_steps':j_mon,
    'max_training_pair_forwards':train,'max_margin_pair_forwards':extra,'max_no_grad_pair_forwards':monitor,
    'max_total_pair_forwards':train+extra+monitor,'max_full_model_backwards':1072,
    'max_logit_only_derivatives':1024,'max_input_tokens':760284,'max_toy_monitor_reward_enumerations':4208,
    'cpu_history_maps':['H','M0','V0','MV0'],'max_cpu_history_maps':24,'counterfactual_model_steps':0,
    'timeout_seconds':7200,'cleanup_grace_seconds':10,'admission_headroom_gib':12,'stop_headroom_gib':2,
    'max_new_artifact_bytes':2*1024**3,'min_initial_free_disk_bytes':8*1024**3,
    'max_extra_managed_cpu_array_bytes':512*1024**2,'stop_log_reserved_bytes':5*1024**2,
    'real_harness_calls':0,'paid_api_calls':0,'new_model_downloads':0,'automatic_retries':0,
    'optimizer':{'name':'AdamW','lr':1e-5,'betas':[.9,.999],'eps':1e-8,'weight_decay':.01,
                 'amsgrad':False,'maximize':False,'foreach':None,'fused':None,'grad_norm_cap':1.0},
    'gates':{'initial_probability_max_abs':1e-5,'pair_probability_max_abs':1e-5,
             'logit_gradient_max_abs':5e-7,'reconstructed_gradient_relative_l2':.05,
             'reconstructed_gradient_min_cosine':.995,'cpu_formula_abs':1e-10,
             'actual_displacement_relative_l2':.01,'actual_parameter_ulp_multiplier':4,
             'actual_parameter_abs_allowance':1e-10,'near_zero_relative_update':1e-12,
             'response_cosine_near_zero_band':.001},
    'initial_adapter_parameter_hash':'f90f22ea8d5c3fc51a7268d67fa56086a52ef8392ecb32523fdc8d2fb132f4df',
    'source_evidence_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources},
    'review_sha256':{p.name:sha(p) for p in sorted(BASE.iterdir()) if p.is_file()},
    'preparation_only':{'budget_arithmetic_passed':True,'model_loads':0,'model_forwards':0,
                        'model_backwards':0,'optimizer_updates':0,'GPU_implementation_validated':False}}
with (BASE/'PLAN.json').open('x') as f:json.dump(plan,f,indent=2)
print(json.dumps({'status':plan['status'],'budget_arithmetic':'PASS','updates':1024,
                  'pair_forwards':10344,'full_backwards':1072,'wall_seconds':7200,
                  'plan_sha256':sha(BASE/'PLAN.json'),'model_operations_this_turn':0},indent=2))
