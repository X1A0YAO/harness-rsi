"""CPU orchestration contracts; no Torch, loading, scoring, or update execution."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import time
from study_contract import Access, Reservations, evaluation_episodes, feedback_payload, training_schedule

B = Path(__file__).resolve().parent
ROOT = B.parents[1]


def main():
    start = time.monotonic()
    checks = []
    def check(label, fn):
        fn()
        checks.append(label)
    def denied(fn):
        try:
            fn()
        except (PermissionError, ValueError):
            return
        raise AssertionError('Expected denial')
    previous = json.loads((ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2/DATA.json').read_text())
    ids = [x['id'] for x in previous['support']]
    schedule = training_schedule(ids)
    assert len(schedule) == 16 and all(not set(r['support_ids']) & set(r['reward_ids']) for r in schedule)
    assert schedule == training_schedule(ids)
    checks.append('16_deterministic_two_support_two_reward_training_groups')
    check('duplicate_train_ids_denied', lambda: denied(lambda: training_schedule(ids[:-1]+ids[:1])))
    # Fixtures are not real reserved evaluation questions; selection remains unexecuted.
    es, eq = [f'fixture/support/{i}' for i in range(4)], [f'fixture/query/{i}' for i in range(8)]
    episodes = evaluation_episodes(es, eq)
    assert len(episodes) == 2 and not set(episodes[0]['query_ids']) & set(episodes[1]['query_ids'])
    checks.append('two_disjoint_outer_adaptation_episode_fixtures')
    access = Access(ids, es, eq)
    check('outer_query_before_seal_denied', lambda: denied(lambda: access.allow('eval_query', eq[:1])))
    check('query_as_training_reward_denied', lambda: denied(lambda: access.allow('train_reward', eq[:1])))
    check('query_as_support_feedback_denied', lambda: denied(lambda: access.allow('eval_parent', eq[:1])))
    access.allow('train_parent', ids)
    access.allow('eval_parent', es)
    rows = [{'task_id': key, 'question': 'Fixture question', 'parent_final': '7', 'strict': True, 'correct': False} for key in es[:2]]
    full = feedback_payload(rows, es[:2], masked=False)
    masked = feedback_payload(rows, es[:2], masked=True)
    assert full[0]['parent_final'] == '7' and masked[0]['parent_final'] == '[MASKED]' and masked[0]['question'] == full[0]['question']
    checks.append('masked_feedback_preserves_questions_not_execution_feedback')
    check('extra_gold_answer_field_denied', lambda: denied(lambda: feedback_payload([{**rows[0], 'gold': '8'}, rows[1]], es[:2], masked=False)))
    check('wrong_feedback_ids_denied', lambda: denied(lambda: feedback_payload(rows, eq[:2], masked=False)))
    # These step calls increment an authorization counter only, no optimizer exists.
    for _ in range(16):
        access.step()
    check('17th_update_counter_denied', lambda: denied(access.step))
    access.seal('a'*64)
    access.allow('eval_query', eq)
    check('training_after_terminal_seal_denied', lambda: denied(lambda: access.allow('train_reward', ids[:1])))
    check('update_after_terminal_seal_denied', lambda: denied(access.step))
    check('resealing_another_checkpoint_denied', lambda: denied(lambda: access.seal('b'*64)))
    ledger = Reservations()
    check('unreserved_request_denied', lambda: denied(ledger.request))
    check('partial_pipeline_reservation_denied', lambda: denied(lambda: ledger.reserve('train_reward', 1, seconds_left=100)))
    check('no_closeout_time_reservation_denied', lambda: denied(lambda: ledger.reserve('train_reward', 8, seconds_left=30)))
    ledger.reserve('train_reward', 8, seconds_left=100)
    check('overlapping_group_reservation_denied', lambda: denied(lambda: ledger.reserve('train_reward', 8, seconds_left=100)))
    check('partial_group_normalization_denied', lambda: denied(ledger.finish))
    for _ in range(8):
        ledger.request()
    ledger.finish()
    for _ in range(15):
        ledger.reserve('train_reward', 8, seconds_left=100)
        for _ in range(8):
            ledger.request()
        ledger.finish()
    check('17th_training_group_not_funded_by_eval_budget', lambda: denied(lambda: ledger.reserve('train_reward', 8, seconds_left=100)))
    for phase, requests in (('train_parent', 16), ('eval_parent', 8), ('eval_query', 80)):
        ledger.reserve(phase, requests, seconds_left=100)
        for _ in range(requests):
            ledger.request()
        ledger.finish()
    assert sum(ledger.used.values()) == 232 and not any(ledger.reserved.values())
    checks.append('all_phase_budgets_232_Executor_conserved')
    ledger.fail()
    check('failure_terminal_no_retry', lambda: denied(lambda: ledger.reserve('eval_query', 2, seconds_left=100)))
    assert not any(x in sys.modules for x in ('torch', 'transformers', 'peft', 'bitsandbytes'))
    checks.append('no_Torch_or_model_package_imports')
    syntax = list(B.glob('*.py'))
    for p in syntax:
        ast.parse(p.read_text())
    result = {'status': 'PASS_CPU_ACCESS_RESERVATION_CONTRACTS_NOT_REAL_WORKER', 'checks': checks, 'check_count': len(checks),
      'Python_AST_files': len(syntax), 'training_schedule': schedule,
      'evaluation_episodes_use_fixtures_only': True, 'new_evaluation_questions_selected': False,
      'actual_optimizer_steps': 0, 'model_loads': 0, 'GPU_operations': 0, 'new_reward_calls': 0,
      'complete_REAL_worker': False, 'training_authorized': False,
      'elapsed_seconds': time.monotonic()-start,
      'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in syntax+[B/'REVIEW.md']},
      'original_training_DATA_sha256': hashlib.sha256((ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2/DATA.json').read_bytes()).hexdigest()}
    with (B/'CPU_CONTRACT_RESULTS.json').open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({'status':result['status'],'checks':len(checks),'syntax_files':len(syntax),'elapsed_seconds':result['elapsed_seconds']}))


if __name__ == '__main__':
    main()
