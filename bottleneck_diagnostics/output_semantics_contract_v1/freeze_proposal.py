"""Freeze the next diagnostic proposal; this does not authorise execution."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    from contracts import CATALOGUE
    cpu=json.loads((B/'CPU_RESULTS.json').read_text());requests=json.loads((B/'PENDING_REQUESTS.json').read_text())
    assert cpu['status']=='PASS_CPU_INTERFACE_CHECKS_SEMANTIC_HEURISTIC_LIMITATIONS_MEASURED'
    assert digest(requests)==cpu['pending_requests_sha256']
    old=ROOT/'bottleneck_diagnostics/format_proposer_probe_v1/PROPOSED_SCOPE.json'
    model=json.loads(old.read_text())['model']
    pins=json.loads((B/'SOURCE_MANIFEST.json').read_text())['source_sha256']
    for name in ('SPEC.md','SOURCE_MANIFEST.json','CPU_RESULTS.json','SEMANTIC_FIXTURE_RESULTS.json','HISTORICAL_SEMANTIC_REPLAY.json',
      'HISTORICAL_FULL_PROMPTS.json','PENDING_REQUESTS.json','PENDING_PROMPT_DIFFS.json','freeze_proposal.py'):
        pins[str((B/name).relative_to(ROOT))]=sha(B/name)
    scope={'status':'PENDING_REVIEW_NOT_AUTHORIZED_NO_REAL_WORKER','seed':42,'model':model,
      'interfaces':{'answer':'Strict whole-payload numeric -> CPU canonical #### value; no text extraction or fallback',
        'proposal':'Unconstrained generation -> exact role-compatible operation ID lookup; no grammar-forced decoding',
        'free_text_triage_is_not_quality_or_execution_permission':True,'catalogue':CATALOGUE},
      'requests_sha256':digest(requests),'source_sha256':pins,
      'caps':{'model_loads':1,'REAL_tokenizer_loads':1,'seeds':[42],'review_requests':8,'proposer_requests':8,'total_model_requests':16,
        'probability_replays':0,'CPU_task_scores':8,'max_prompt_tokens':2048,'all_generation_max_new_tokens':64,
        'input_tokens':32768,'output_tokens_including_EOS':1024,'root_forward_attempts':1024,'root_fed_token_upper_bound':33776,
        'backwards':0,'updates':0,'paid_API_calls':0,'new_model_copy_bytes':0,'wall_seconds_including_admission':900,
        'inside_finalisation_reserve_seconds':15,'cleanup_seconds':10,'new_artifact_bytes':67108864,'retries':0},
      'axis_A':'4 fixed historical drafts, paired F0 legacy vs strict numeric VALUE, greedy, SAME64token cap both arms',
      'axis_B':'4 old paired streams, FREE_TEXT=previous P1 vs OP_ID menu, frozen old feedback, same sampling policy; no candidates executed',
      'criteria':{'A_raw_value_accept_min':3,'A_questions':4,'A_correct_not_below_concurrent_F0':True,
        'A_keep_correct_task':'gsm8k/train/02635','B_role_compatible_IDs_required':4,'B_draws':4,
        'B_non_BASE_required_in_each_slot':True,'passing_allows_only_proposing_next_small_utility_test':True,
        'no_automatic_Harness_training_or_main_experiment':True},
      'technical_failure_stops_without_retry':True,'invalid_model_payload_is_measured_not_resampled':True,
      'REAL_worker_and_journal_CPU_integration_still_required':True,'CPU_tokenizer_initialisations_this_preparation':1}
    dump(B/'PENDING_SCOPE.json',scope)
    dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'kind':'USER_EXPLICIT_NEW_GPU_SCOPE','scope_sha256':digest(scope),
      'approval_reference':None,'note':'Current user request authorises CPU validation and design only; no model loading or training.'})
    print(json.dumps({'status':scope['status'],'scope_sha256':digest(scope),'source_pins':len(pins),'requests_sha256':digest(requests)}))
if __name__=='__main__':main()
