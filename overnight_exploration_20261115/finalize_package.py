"""Final local evidence/budget audit. No model, generation, scoring or training."""
import ast,hashlib,json,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def dump(p,value):
 with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
def main():
 start=time.monotonic();probe=B/'new_question_interaction_v1';a=read(probe/'ANALYSIS.json');w=a['worker'];s=read(probe/'real_supervision/supervisor.json')
 assert a['status']=='COMPLETE_NEW_TASK_INTERACTION_ANALYSIS' and s['cleanup']['confirmed_no_live_owned'] is True
 assert a['exit']['status']=='COMPLETE' and a['exit']['global_elapsed_seconds']<=1800
 assert w['model_loads']==1 and w['Executor_requests']==64 and w['Proposer_requests']==w['backwards']==w['updates']==0
 assert w['input_tokens']<=131072 and w['output_tokens']<=18432 and w['root_fed_tokens']<=149504
 assert a['correct_counts']=={'D0R0':6,'D0R1':4,'D1R0':5,'D1R1':5} and set(a['strict_counts'].values())=={8}
 assert a['all16_duplicate_draft_pairs_exact'] and not a['illegal_final_outputs']
 assert a['draft_length_terminations']==a['review_length_terminations']==0
 ds=read(probe/'DATA_SOURCE.json');assert not set(ds['selected_ids'])&set(ds['historical_ids'])
 assert not set(ds['selected_ids'])&set(ds['excluded_reserved_evaluation_ids'])
 paths=[ROOT/'bottleneck_diagnostics'/f'finite_menu_training_worker_20261115_v{v}' for v in (1,2)]
 pins=0
 for folder in [probe]+paths:
  for path,expected in read(folder/'IMPLEMENTATION.json')['source_sha256'].items():
   assert sha(ROOT/path)==expected,path
   pins+=1
 for folder in paths:
  assert read(folder/'AUTHORIZATION_PENDING.json')['approved'] is False
  assert not any((folder/n).exists() for n in ('real_execution','real_supervision','REAL_RESERVATION.json'))
 phase_data=[('saved_trace',B/'saved_trace_analysis/RESULTS.json','elapsed_seconds'),
  ('COMA_exact',B/'coma_assumptions/RESULTS.json','CPU_seconds'),('known_table_selection',B/'SUPPORT_SELECTION_RESULTS.json','elapsed_seconds'),
  ('new_probe_data',probe/'DATA_PREPARATION_RESULT.json','elapsed_seconds'),('new_probe_CPU',probe/'CPU_RESULTS.json','elapsed_seconds')]
 # Conservatively include related CPU preparation earlier in the same work, before the side-chat boundary.
 prep=ROOT/'bottleneck_diagnostics/finite_menu_training_preparation_20261115_v1'
 phase_data += [('policy_core',prep/'cpu_execution/RESULTS.json','elapsed_seconds'),('policy_contracts',prep/'CPU_CONTRACT_RESULTS.json','elapsed_seconds'),
  ('policy_assets',prep/'assets/RESULTS.json','CPU_seconds'),('policy_finalization',prep/'CPU_FINALIZATION_RESULTS.json','CPU_seconds'),
  ('worker_v1',paths[0]/'CPU_RESULTS.json','elapsed_seconds'),('scalar_probe',paths[0]/'CPU_SCALAR_HASH_PROBE.json','elapsed_seconds'),
  ('worker_v2',paths[1]/'CPU_RESULTS.json','elapsed_seconds'),('tensor_utility',paths[1]/'CPU_TENSOR_RESULTS.json','elapsed_seconds')]
 phases=[{'name':name,'observed_elapsed_seconds':read(path)[key],'source_sha256':sha(path)} for name,path,key in phase_data]
 total=sum(p['observed_elapsed_seconds'] for p in phases);assert total<600
 allfolders=[B]+paths;bytes_total=sum(p.stat().st_size for folder in allfolders for p in folder.rglob('*') if p.is_file())
 assert bytes_total<512*1024**2
 syntax=list(B.rglob('*.py'))+[p for folder in paths for p in folder.glob('*.py')]
 for p in syntax:ast.parse(p.read_text(),filename=str(p))
 ledger={'status':'BOUNDED_PACKAGE_LOCAL_AUDIT_PASS_MODEL_WORK_TERMINAL',
  'actual_new_model_loads':1,'actual_new_Executor_requests':64,'actual_new_Proposer_requests':0,
  'input_tokens':w['input_tokens'],'new_tokens_including_EOS':w['output_tokens'],'root_forwards':w['root_forward_attempts'],
  'root_fed_tokens':w['root_fed_tokens'],'model_phase_wall_seconds':a['exit']['global_elapsed_seconds'],
  'actual_backwards':0,'actual_optimizer_updates':0,'paid_API_calls':0,'model_retries':0,'new_adapters_loaded':0,
  'all_new_model_work_finished':True,'owned_processes_cleanup_confirmed':True,
  'CPU_elapsed_conservative_phases':phases,'CPU_elapsed_conservative_total_seconds':total,'CPU_synthetic_cap_seconds':600,
  'current_new_artifact_bytes_including_raw_and_archives':bytes_total,'artifact_cap_bytes':512*1024**2,
  'source_pin_checks':pins,'Python_AST_files':len(syntax),'external_papers_reproduced':False,
  'new_training_worker_still_not_executed':True,'B_GPU_still_not_executed':True,
  'stop_after_package_for_user_morning_acceptance':True,'ACL_paper_goal_complete':False,
  'local_audit_seconds':time.monotonic()-start}
 dump(B/'RUN_LEDGER.json',ledger)
 print(json.dumps({k:ledger[k] for k in ('status','actual_new_Executor_requests','new_tokens_including_EOS','CPU_elapsed_conservative_total_seconds','source_pin_checks','Python_AST_files','current_new_artifact_bytes_including_raw_and_archives')}))
if __name__=='__main__':main()
