"""Offline new-contract replay scored with unchanged original numeric parser."""
import hashlib,importlib.util,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];old=B.parent/'glm_executor_probe_20261117_v3'
spec=importlib.util.spec_from_file_location('contracts',ROOT/'bottleneck_diagnostics/output_semantics_contract_v1/contracts.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
plan=json.loads((old/'RUN_PLAN.json').read_text());gold={t['id']:t['gold'] for t in plan['tasks']}
replay=json.loads((B/'SAVED_RESPONSE_REPLAY.json').read_text());by={r['index']:r for r in replay['replays']};rows=[]
for p in sorted(old.glob('*_review_request.json')):
    q=json.loads(p.read_text());v=by[q['index']];text=v['answer'];packet=c.answer_value(text,role='EXECUTOR_VALUE')
    metric=c._metric.score(packet['rendered'] if packet['accepted'] else '',c._metric.parse_number(gold[q['task_id']]))
    rows.append({'task_id':q['task_id'],'harness':q['harness'],'answer_new_contract':text,'strict':packet['accepted'],'correct':bool(metric['numeric_correct'])})
for text in ['Simple. 45.\n45','The answer is 45','#### 45','45 apples','45\n46']:
    assert not c.answer_value(text,role='EXECUTOR_VALUE')['accepted']
assert c.answer_value('45',role='EXECUTOR_VALUE')['accepted']
assert len(rows)==8 and all(r['strict'] and r['correct'] for r in rows)
with (B/'STRICT_REPLAY_RESULTS.json').open('x') as f:json.dump({'status':'PASS_ORIGINAL_STRICT_PARSER_OFFLINE_REPLAY','note':'New protocol offline diagnostic only; historical primary scores remain3/4 and4/4. No new experiment/improvement claim.','reviews':rows,'new_protocol_offline_counts':{'BASE_BASE':'4/4','QUANTITIES_BASE':'4/4'},'invalid_numeric_text_cases_rejected':5,'new_API_calls':0,'parser_sha256':hashlib.sha256((ROOT/'bottleneck_diagnostics/output_semantics_contract_v1/contracts.py').read_bytes()).hexdigest()},f,indent=2)
print('PASS8 saved reviews and5 original strict-format rejections;no rescoring of historical primary files')
