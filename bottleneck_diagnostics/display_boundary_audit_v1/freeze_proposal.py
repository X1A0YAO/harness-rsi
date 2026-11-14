"""Bind a pending factorial design. No authorisation, worker or model load."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def dump(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    from build_factorial import FOOTER_OLD,FOOTER_NEW
    requests=json.loads((B/'PENDING_REQUESTS.json').read_text());cpu=json.loads((B/'CPU_RESULTS.json').read_text())
    assert digest(requests)==cpu['pending_requests_sha256']
    model=json.loads((ROOT/'bottleneck_diagnostics/output_semantics_contract_v1/PENDING_SCOPE.json').read_text())['model']
    pins=json.loads((B/'SOURCE_MANIFEST.json').read_text())['source_sha256']
    for name in ('SOURCE_MANIFEST.json','CPU_RESULTS.json','HISTORICAL_DIAGNOSIS.json','PREFIX_TRACES.json','PENDING_REQUESTS.json',
      'PENDING_PROMPT_DIFFS.json','freeze_proposal.py'):
        pins[str((B/name).relative_to(ROOT))]=sha(B/name)
    scope={'status':'PENDING_REVIEW_NO_REAL_WORKER_NOT_AUTHORIZED','seed':42,'model':model,
      'source_sha256':pins,'requests_sha256':digest(requests),
      'design':{'factorial':'2x2 within each of four historical streams','draws_per_cell':4,'conditions':['D0F0','D1F0','D0F1','D1F1'],
        'D0':'Original inline ID:description menu','D1':'ID-only menu plus ordered definitions; same role-compatible facts/order',
        'F0':FOOTER_OLD,'F1':FOOTER_NEW,'positions_counterbalanced':True,
        'same_initial_local_RNG_in_all_four_conditions_for_each_stream':True,
        'no_Executor_or_VALUE_requests':True,'no_candidate_executions':True,
        'parser_unchanged':True,'no_prefix_salvage_BASE_fallback_forced_EOS_or_grammar_constraint':True},
      'caps':{'model_loads':1,'REAL_tokenizer_loads':1,'model_requests':16,'all_new_token_caps':64,
        'proposer_requests':16,'Executor_requests':0,'CPU_task_scores':0,'probability_replays':0,
        'max_input_per_request':2048,'input_tokens':32768,'output_tokens_including_EOS':1024,
        'root_forward_attempts':1024,'root_fed_tokens':33776,'backwards':0,'updates':0,'paid_API_calls':0,
        'wall_seconds_including_admission':900,'inside_finalization_reserve_seconds':15,'cleanup_seconds':10,
        'artifact_bytes':67108864,'new_model_copy_bytes':0,'retries':0},
      'criteria':{'D1F1_strict_valid_IDs_required':4,'D1F1_draws':4,'non_BASE_required_in_each_slot':True,
        'preserve_current_positive_control':'candidate1/review_instruction',
        'single_factor_support_net_rescues_min_across_8_paired_comparisons':2,
        'single_factor_support_regressions_max':0,'interaction_must_be_reported':True,
        'no_significance_or_utility_claim':True,'VALUE_gate_remains_failed_not_retested':True,
        'passing_does_not_authorize_next_experiment_or_Harness_training':True},
      'technical_failure_stops_no_retry':True,'invalid_payloads_are_measurements_not_resampling_triggers':True,
      'new_REAL_worker_and_journal_CPU_integration_required':True}
    dump(B/'PENDING_SCOPE.json',scope)
    dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'kind':'USER_EXPLICIT_NEW_GPU_SCOPE','scope_sha256':digest(scope),
      'approval_reference':None,'note':'Current user request is CPU/log diagnosis and design only. No model load or training.'})
    print({'scope_sha256':digest(scope),'requests_sha256':digest(requests),'approved':False})
if __name__=='__main__':main()
