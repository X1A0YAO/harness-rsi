"""Check the new manuscript claims against saved source records, stdlib only."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
def read(p):return json.loads((ROOT/p).read_text())
def sha(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
controls=read('bottleneck_diagnostics/resume_seed42_v1/analysis/AUDIT.json')['arms']
assert abs(controls['CE_main']['final']['J']-.2793334096006397)<1e-14
assert abs(controls['EXACT_J_main']['final']['J']-.3207458106790493)<1e-14
assert controls['CE_main']['improved_correct_pairs']==8 and controls['EXACT_J_main']['improved_correct_pairs']==5
stop=read('bottleneck_diagnostics/optimizer_history_execution_v2/STOP_AUDIT.json')
assert stop['counts']['updates']==16 and stop['failed_gate']['relative_l2']>.05
summary=read('bottleneck_diagnostics/optimizer_history_execution_v2/execution/summary.json')
assert summary['status']=='STOP_NO_RETRY' and summary['completed_seeds']==[]
assert not (ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed43').exists()
assert not (ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/CE').exists()
fixture=read('bottleneck_diagnostics/backward_scaling_cpu_v1/RESULTS.json')
assert fixture['status']=='PASS_CPU_FIXTURE' and not fixture['cuda_initialized']
assert fixture['counts']['optimizer_updates']==fixture['counts']['Qwen_loads']==0
assert max(v['absolute_l2'] for v in fixture['results']['torch.float64']['paths'].values())<=1e-10
assert fixture['results']['torch.bfloat16']['paths']['B']['relative_l2']==0
assert abs(fixture['results']['torch.bfloat16']['paths']['C']['relative_l2']-.0018764033595285404)<1e-14
endpoint=read('bottleneck_diagnostics/endpoint_geometry_v1/execution/result.json')
assert endpoint['projections']['J']['sign'][2:6:2]==['negative','negative']
paths=['paper/MANUSCRIPT.md','paper/revisions/MANUSCRIPT_before_mechanism_update_20261113.md',
 'paper/NUMERICAL_CLAIM_QUALIFICATION_20261113.md',
 'bottleneck_diagnostics/resume_seed42_v1/analysis/AUDIT.json',
 'bottleneck_diagnostics/optimizer_history_execution_v2/STOP_AUDIT.json',
 'bottleneck_diagnostics/optimizer_history_execution_v2/execution/summary.json',
 'bottleneck_diagnostics/endpoint_geometry_v1/execution/result.json',
 'bottleneck_diagnostics/gradient_mismatch_cpu_v1/RESULTS.json',
 'bottleneck_diagnostics/backward_scaling_cpu_v1/RESULTS.json',
 'bottleneck_diagnostics/backward_scaling_cpu_v1/check_paths.py']
result={'status':'PASS_SAVED_EVIDENCE_MANUSCRIPT_UPDATE','new_Qwen_operations':0,
 'new_optimizer_updates':0,'tiny_CPU_fixture_is_not_Qwen_evidence':True,
 'actual_joint_gradient_at_Exact_J48_unverified':True,'ACL_objective_complete':False,
 'input_sha256':{p:sha(p) for p in paths},'audit_source_sha256':sha('paper/audit_mechanism_update.py')}
with (ROOT/'paper/MECHANISM_UPDATE_AUDIT.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'},indent=2))
