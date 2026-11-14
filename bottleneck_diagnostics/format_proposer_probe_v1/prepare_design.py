"""Freeze a design from historical artifacts; stdlib, no model/tokenizer imports."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
OLD=ROOT/'overnight_exploration_20261113/frozen_pilot_ready_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
def main():
    source=json.loads((OLD/'REAL_SCOPE.json').read_text())
    assert digest(source)=='1832a221ee2427d87bc3638e644fda4bc12965fb75d573850d9bc77894479544'
    requests=[json.loads(s) for s in (OLD/'gpu_execution/flow/requests.jsonl').read_text().splitlines()]
    events=[json.loads(s) for s in (OLD/'gpu_execution/flow/events.jsonl').read_text().splitlines()]
    oldflow=json.loads((OLD/'gpu_execution/flow/summary.json').read_text())
    results={x['receipt']:x['result'] for x in events if x['event']=='generation_result'}
    snapshots=[]
    for evaluation in oldflow['support']['parent']:
        task=evaluation['task_id'];pairs=[x for x in requests if x['role']=='executor' and x['phase']=='initial' and x['task_ids']==[task] and x['metadata']['harness']=='parent']
        assert len(pairs)==2
        draft,review=pairs
        snapshots.append({'task_id':task,'draft_receipt':draft['receipt'],'review_receipt':review['receipt'],
          'draft_kept_ids_sha256':digest(results[draft['receipt']]['kept_ids']),
          'F0_review_prompt_ids_sha256':digest(review['input_ids']),
          'F0_prompt_tokens':len(review['input_ids'])})
    actors=[x for x in requests if x['role']=='proposer'];assert len(actors)==4
    pins=dict(source['source_sha256'])
    paths=['overnight_exploration_20261113/frozen_pilot_ready_v1/'+x for x in ('REAL_SCOPE.json','REAL_COMPLETE_LOGS_20261114.zip',
      'gpu_execution/flow/requests.jsonl','gpu_execution/flow/events.jsonl','gpu_execution/flow/summary.json','gpu_execution/backend_trace.jsonl','real_authorization_20261114/AUDIT.json')]
    paths += ['bottleneck_diagnostics/telemetry_closeout_v2/'+x for x in ('closeout.py','launch_v2.py','cpu_checks.py','CPU_RESULTS.json')]
    for p in paths:pins[p]=sha(ROOT/p)
    scope={'schema_version':1,'status':'DESIGN_ONLY_NOT_RUNNABLE_NOT_APPROVED','seed':42,
      'model':{'name':'Qwen3-1.7B','revision':source['model_revision'],'native_path':source['native_path'],
        'quantization':'NF4 double quant BF16','attention':'sdpa','eval':True,'adapter':None,
        'native_files':source['native_files'],'versions':source['versions'],'GPU_name':'NVIDIA GeForce RTX 4060 Ti'},
      'caps':{'model_loads':1,'tokenizer_loads':1,'executor_review_requests':8,'proposer_generation_requests':8,
        'generation_requests':16,'score_replay_requests':0,'total_high_level_model_requests':16,
        'CPU_metric_evaluations':8,'conditional_review_episodes':8,'max_prompt_tokens':2048,
        'max_review_new_tokens':512,'max_proposer_new_tokens':64,'total_input_tokens':32768,
        'total_output_tokens_including_EOS':4608,'root_forward_attempts':4608,
        'root_fed_tokens_upper_bound':37360,'backwards':0,'updates':0,'paid_API_calls':0,
        'wall_seconds_including_preflight':900,'inside_finalization_reserve_seconds':15,'cleanup_seconds':10,
        'new_artifact_bytes':67108864,'new_model_copy_bytes':0,'retries':0},
      'format_axis':{'harness':'historical parent','fixed_historical_drafts':snapshots,
        'F0':'End with one final line: #### <number>. No text after it.',
        'F1':'End with exactly one final line containing four hash signs, one space, and the computed numerical answer. Write the actual number, not placeholder words or angle brackets. Put no text after that line.',
        'order':'For each of the four frozen support IDs: F0 then F1; no new draft generation',
        'evaluation':'Unchanged unique-final-hash-exact-rational-v1; no extraction or reward changes'},
      'proposer_axis':{'fixed_feedback':'Historical shared_context in backend_trace; never use new format-axis outputs',
        'P0':'Original feedback-v2 prompt, exact historical prompt IDs required',
        'P1_delete_exact_header_sentence':'The instruction must apply to other questions; do not copy an example answer.',
        'P1_constraint':'Remove only that sentence from HEADER; no other scaffold, payload, role, slot or decoder changes',
        'paired_streams':[{'candidate':x['metadata']['candidate'],'slot':x['metadata']['slot'],
          'historical_receipt':x['receipt'],'prompt_ids_sha256':digest(x['input_ids']),'prompt_tokens':len(x['input_ids']),
          'stream_id':x['stream_id']} for x in actors],
        'order':'candidate0 draft P0/P1, candidate0 review P0/P1, candidate1 draft P0/P1, candidate1 review P0/P1',
        'decoder':'temperature1 top_p1 top_k0; local Generator; same saved stream for paired P0/P1; cold KV every request',
        'no_children_executed':True,'no_selection':True,'semantic_failure_is_measurement_not_resampling_trigger':True},
      'source_sha256':pins,'future_implementation_required':True,
      'not_approved_by_current_CPU_and_design_request':True}
    dump(B/'PROPOSED_SCOPE.json',scope)
    dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'scope_sha256':digest(scope),'kind':'USER_EXPLICIT_NEW_GPU_SCOPE',
      'approval_reference':None,'note':'Current request authorises CPU repair/design only. No model loading or execution.'})
    print(json.dumps({'status':'DESIGN_FROZEN_NOT_EXECUTABLE','scope_sha256':digest(scope),'source_pins':len(pins),'support_tasks':len(snapshots)}))
if __name__=='__main__':main()
