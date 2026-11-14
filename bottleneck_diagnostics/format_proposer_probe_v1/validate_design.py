"""Read-only validation of source bindings and budget arithmetic, not inference."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def main(output='DESIGN_CHECKS.json'):
    s=json.loads((B/'PROPOSED_SCOPE.json').read_text());a=json.loads((B/'AUTHORIZATION_PENDING.json').read_text());c=s['caps']
    assert a['approved'] is False and a['scope_sha256']==digest(s)
    assert s['future_implementation_required'] and s['not_approved_by_current_CPU_and_design_request']
    assert all(sha(ROOT/p)==h for p,h in s['source_sha256'].items())
    tasks=s['format_axis']['fixed_historical_drafts'];assert len(tasks)==len({x['task_id'] for x in tasks})==4
    streams=s['proposer_axis']['paired_streams'];assert len(streams)==len({x['stream_id'] for x in streams})==4
    assert {(x['candidate'],x['slot']) for x in streams}=={(i,n) for i in (0,1) for n in ('draft_instruction','review_instruction')}
    assert c['executor_review_requests']==4*2 and c['proposer_generation_requests']==4*2
    assert c['generation_requests']==c['total_high_level_model_requests']==8+8 and c['score_replay_requests']==0
    assert c['total_input_tokens']==16*2048
    assert c['total_output_tokens_including_EOS']==8*512+8*64==c['root_forward_attempts']
    assert c['root_fed_tokens_upper_bound']==c['total_input_tokens']+c['total_output_tokens_including_EOS']-16
    assert c['wall_seconds_including_preflight']-c['inside_finalization_reserve_seconds']==885
    assert c['backwards']==c['updates']==c['paid_API_calls']==c['new_model_copy_bytes']==c['retries']==0
    report={'status':'PASS_DESIGN_ARTIFACT_AND_BUDGET_CHECKS_NOT_GPU_EXECUTION_READY','scope_sha256':digest(s),
      'source_hashes_checked':len(s['source_sha256']),'old_request_and_draft_snapshots':4,'paired_streams':4,
      'new_model_tokenizer_GPU_API_calls':0,'prompt_tokenization_checked':False,
      'remaining_gates':['New worker/controller scope implementation and CPU journal/renderer tests',
        'User review of bounded execution','Fresh admission and exact F0/P0 token-ID reproduction before one model load'],
      'caps':c}
    target=(B/output).resolve()
    assert target.parent==B.resolve() and target.suffix=='.json'
    with target.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(report))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default='DESIGN_CHECKS.json')
    main(p.parse_args().output)
