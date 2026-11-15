"""Post-hoc support/query split sensitivity on the saved new eight-task table."""
import hashlib
import itertools
import json
from pathlib import Path
import time

B = Path(__file__).resolve().parent


def main():
    start = time.monotonic()
    p = B/'new_question_interaction_v1/ANALYSIS.json'
    data = json.loads(p.read_text())
    tasks = data['tasks']
    order = ('D0R0', 'D0R1', 'D1R0', 'D1R1')
    assert len(tasks) == 8 and data['status'] == 'COMPLETE_NEW_TASK_INTERACTION_ANALYSIS'
    results = []
    for size in (2, 4):
        folds = []
        for support in itertools.combinations(range(8), size):
            available = [i for i in range(8) if i not in support]
            for query in itertools.combinations(available, 4):
                scores = {cfg: sum(tasks[i]['correct'][cfg] for i in support) for cfg in order}
                chosen = min(order, key=lambda cfg: (-scores[cfg], order.index(cfg)))
                selected = sum(tasks[i]['correct'][chosen] for i in query)
                parent = sum(tasks[i]['correct']['D0R0'] for i in query)
                folds.append({'support_ids': [tasks[i]['task_id'] for i in support],
                              'query_ids': [tasks[i]['task_id'] for i in query],
                              'support_scores': scores, 'chosen': chosen,
                              'query_selected_correct': selected, 'query_parent_correct': parent})
        assert len(folds) == (420 if size == 2 else 70)
        result = {'support_size': size, 'query_size': 4, 'folds': len(folds),
                  'selected_query_mean': sum(f['query_selected_correct'] for f in folds)/(4*len(folds)),
                  'parent_query_mean': sum(f['query_parent_correct'] for f in folds)/(4*len(folds)),
                  'better_folds': sum(f['query_selected_correct']>f['query_parent_correct'] for f in folds),
                  'worse_folds': sum(f['query_selected_correct']<f['query_parent_correct'] for f in folds),
                  'same_folds': sum(f['query_selected_correct']==f['query_parent_correct'] for f in folds),
                  'chosen_counts': {cfg: sum(f['chosen']==cfg for f in folds) for cfg in order},
                  'hypothetical_fresh_search_and_paired_query_Executor_cost_per_fold': size*4*2+4*2*2,
                  'all_folds': folds}
        assert result['parent_query_mean'] == .75
        results.append(result)
    result = {'status': 'PASS_POSTHOC_KNOWN_TABLE_SUPPORT_SELECTION_SENSITIVITY', 'panels': results,
              'not_independent_final_test': True, 'not_Proposer_learning_or_model_adaptation': True,
              'actual_source_acquisition_requests': 64, 'new_model_requests': 0, 'new_model_loads': 0,
              'new_task_scores': 0, 'GPU_operations': 0, 'parameter_updates': 0,
              'elapsed_seconds': time.monotonic()-start,
              'source_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with (B/'SUPPORT_SELECTION_RESULTS.json').open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({'status': result['status'], 'panels': [{k:v for k,v in r.items() if k!='all_folds'} for r in results]}))


if __name__ == '__main__': main()
