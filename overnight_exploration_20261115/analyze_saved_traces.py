"""Read measured grid traces; never regenerate outputs or recompute task rewards."""
import hashlib
import json
from pathlib import Path
import time

B = Path(__file__).resolve().parent
ROOT = B.parent
SOURCE = ROOT/'bottleneck_diagnostics/config_coverage_20261115_v1'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    start = time.monotonic()
    out = B/'saved_trace_analysis'
    out.mkdir(exist_ok=False)
    data, flow, gold, analysis = [read(SOURCE/p) for p in ('DATA.json', 'real_execution/flow/summary.json', 'GOLD.json', 'ANALYSIS.json')]
    items = flow['pipelines']
    assert len(items) == 36
    rows, tasks, duplicates = [], [], []
    for task in data['support']:
        selected = [p for p in items if p['task_id'] == task['id']]
        assert len(selected) == 9
        for p in selected:
            row = {'task_id': task['id'], 'configuration': p['configuration']['id'], 'pipeline': p['pipeline'],
              'draft': {k: p['draft']['result'][k] for k in ('text', 'finish_reason', 'generated_ids', 'kept_ids')},
              'review': {k: p['review']['result'][k] for k in ('text', 'finish_reason', 'generated_ids', 'kept_ids')},
              'strict': p['review']['answer_interface']['accepted'], 'strict_reason': p['review']['answer_interface']['reason'],
              'correct': bool(p['review']['metric']['numeric_correct']),
              'draft_receipt': p['draft']['receipt'], 'review_receipt': p['review']['receipt']}
            rows.append(row)
        for d in range(3):
            same = [p for p in selected if p['configuration']['id'].startswith('D'+str(d))]
            assert len(same) == 3
            identical = all(p['draft']['result']['generated_ids'] == same[0]['draft']['result']['generated_ids'] for p in same)
            assert identical
            duplicates.append({'task_id': task['id'], 'draft_operation_index': d, 'pipelines': [p['pipeline'] for p in same],
              'identical_generated_token_ids': identical})
        correct, strict = sum(p['review']['metric']['numeric_correct'] for p in selected), sum(p['review']['answer_interface']['accepted'] for p in selected)
        tasks.append({'task_id': task['id'], 'question': task['question'], 'gold': gold[task['id']],
          'correct_of9': correct, 'strict_of9': strict,
          'final_category': 'ALL_SUCCESS' if correct == 9 else ('ALL_FAILURE' if correct == 0 else 'MIXED'),
          'matrix': [[int(next(p for p in selected if p['configuration']['id'] == f'D{d}R{r}')['review']['metric']['numeric_correct']) for r in range(3)] for d in range(3)]})
    assert [r['matrix'] for r in tasks] == analysis['matrix']
    def by(task, config): return next(r for r in rows if r['task_id'] == task and r['configuration'] == config)
    interactions = []
    for task in ('gsm8k/train/03497', 'gsm8k/train/03610'):
        a, b, c, d = [by(task, cfg) for cfg in ('D0R0', 'D1R0', 'D0R1', 'D1R1')]
        assert b['draft']['generated_ids'] == d['draft']['generated_ids']
        interactions.append({'task_id': task, 'R00_R10_R01_R11': [int(x['correct']) for x in (a, b, c, d)],
          'review_change_effect_given_D1': int(d['correct'])-int(b['correct']),
          'interaction': int(d['correct'])-int(b['correct'])-int(c['correct'])+int(a['correct']),
          'D1_same_exact_draft': True, 'D1_draft_text': b['draft']['text'], 'R0_output': b['review']['text'], 'R1_output': d['review']['text'],
          'both_reviews_strict': b['strict'] and d['strict'], 'source_pipelines': [x['pipeline'] for x in (a, b, c, d)]})
    illegal = [r for r in rows if not r['strict']]
    assert len(illegal) == 1 and illegal[0]['configuration'] == 'D2R2'
    finish_counts = {stage: {reason: sum(r[stage]['finish_reason'] == reason for r in rows) for reason in ('eos', 'length')} for stage in ('draft', 'review')}
    result = {'status': 'PASS_SAVED_TRACE_FORENSICS_NO_NEW_MODEL_WORK', 'tasks': tasks, 'interactions': interactions,
      'all_draft_token_repetition_controls': duplicates, 'illegal_outputs': illegal, 'finish_counts': finish_counts,
      'sum_opposite_D1R1_effects': sum(x['review_change_effect_given_D1'] for x in interactions),
      'new_model_loads': 0, 'new_model_requests': 0, 'new_scoring_calls': 0, 'GPU_operations': 0, 'updates': 0,
      'elapsed_seconds': time.monotonic()-start,
      'source_sha256': {str((SOURCE/p).relative_to(ROOT)): sha(SOURCE/p) for p in ('DATA.json', 'real_execution/flow/summary.json', 'GOLD.json', 'ANALYSIS.json')},
      'analysis_code_sha256': sha(Path(__file__))}
    for name, value in (('RESULTS.json', result), ('TRACE_EXCERPTS.json', rows)):
        with (out/name).open('x') as f: json.dump(value, f, indent=2, allow_nan=False)
    print(json.dumps({'status': result['status'], 'tasks': [(r['task_id'], r['correct_of9'], r['strict_of9']) for r in tasks],
      'finish_counts': finish_counts, 'elapsed_seconds': result['elapsed_seconds']}))


if __name__ == '__main__': main()
