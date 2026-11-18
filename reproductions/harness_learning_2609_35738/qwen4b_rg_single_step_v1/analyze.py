"""Build an auditable paired analysis from the frozen execution logs."""
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'adapted_grpo_rloo_v1'))
from common import dump, read
from local_model import sampling_for

EXEC = HERE / 'execution'


def compare(base, candidate):
    old = read(EXEC / 'tasks' / (base['task_key'] + '.json'))
    new = read(EXEC / 'tasks' / (candidate['task_key'] + '.json'))
    if old['public_input']['question'] != new['public_input']['question']:
        raise RuntimeError('Analysis pairing differs in public task')
    if base['solver_seed'] != candidate['solver_seed']:
        raise RuntimeError('Analysis pairing differs in sampling seed')
    calls = lambda row: [e for e in row['events'] if e['kind'] == 'solver']
    old_calls, new_calls = calls(old), calls(new)
    rpc = lambda rows: [(e['messages'], e['kwargs']) for e in rows]
    surface = lambda rows: [(e['messages'], sampling_for('solver', e['kwargs'])) for e in rows]
    return {'item': base['item'], 'seed_score': base['score'], 'candidate_score': candidate['score'],
            'delta': candidate['score'] - base['score'], 'seed_calls': base['solver_calls'],
            'candidate_calls': candidate['solver_calls'], 'same_solver_requests': rpc(old_calls) == rpc(new_calls),
            'same_effective_solver_inputs': surface(old_calls) == surface(new_calls),
            'same_solver_completions': [e['solver_response'] for e in old_calls] ==
                                       [e['solver_response'] for e in new_calls],
            'candidate_api_flags': [e['kwargs'] for e in new_calls],
            'same_answer': base['answer'] == candidate['answer'],
            'seed_tagged': base['tagged'], 'candidate_tagged': candidate['tagged'],
            'candidate_status': candidate['status']}


def main():
    results = read(EXEC / 'RESULTS.json')
    status = read(HERE / 'EXIT.json')
    if results['status'] != 'COMPLETE' or status['exit_code'] != 0 or not status['model_process_exited']:
        raise RuntimeError('Full run did not complete')
    summary = {'status': 'COMPLETE', 'families': {}, 'telemetry': results['telemetry'],
               'wall_seconds': status['elapsed_seconds']}
    for name, data in results['families'].items():
        summary['families'][name] = family_results(data)
    eligible = [f['metrics']['heldout'] for f in summary['families'].values()
                if f['metrics']['heldout']['seed'] < 1]
    summary['nonsaturated_macro_average'] = {
        'families': len(eligible), 'seed': mean(m['seed'] for m in eligible),
        'mean_official': mean(m['mean_official'] for m in eligible),
        'mean_zero_failure': mean(m['mean_zero_failure'] for m in eligible),
        'mean_best_official_oracle': mean(m['best_official_oracle'] for m in eligible)} if eligible else None
    solver = [read(p) for p in sorted(EXEC.glob('solver_*_generation.json'))]
    proposer = [read(p) for p in sorted(EXEC.glob('*_branch_*_generation.json'))]
    summary['generation'] = {kind: {'requests': len(rows),
           'prompt_tokens': sum(len(r['prompt_ids']) for r in rows),
           'new_tokens': sum(len(r['completion_ids']) for r in rows),
           'capped_requests': sum(r['truncated'] for r in rows)}
           for kind, rows in [('solver', solver), ('proposer', proposer)]}
    if sum(d['new_tokens'] for d in summary['generation'].values()) != results['telemetry']['counts']['new_tokens']:
        raise RuntimeError('Token counters differ from generation logs')
    bad_pairs = [p for family in summary['families'].values() for branch in family['candidates']
                 for pairs in branch['pairs'].values() for p in pairs
                 if p['same_effective_solver_inputs'] and p['seed_calls'] == p['candidate_calls'] == 1
                 and not p['same_solver_completions']]
    summary['identical_model_inputs_different_completions'] = bad_pairs
    dump(HERE / 'SUMMARY.json', summary)
    for name, family in summary['families'].items():
        print(name, {s: {k: v for k, v in data.items() if k != 'slots'}
                     for s, data in family['metrics'].items()})
        for candidate in family['candidates']:
            print(' ', candidate)
    print('generation', summary['generation'])
    print('telemetry', summary['telemetry'])


def family_results(data):
    audited = []
    for row in data['candidates']:
        generation = read(EXEC / (row['key'] + '_generation.json'))
        pair = {}
        for split in ('dev', 'heldout'):
            if split not in row:
                continue
            pair[split] = [compare(old, new) for old, new in
                zip(data['seed_' + split]['rows'], row[split]['rows'])]
        audited.append({'key': row['key'], 'status': row['status'], 'errors': row['parse_errors'],
                'detail': row['detail'], 'n_blocks': row['n_blocks'], 'manifest': row['manifest'],
                'explicit_noop': row['explicit_noop'], 'ast_changed': row['ast_changed'],
                'truncated': row['truncated'], 'new_tokens': len(generation['completion_ids']),
                'pairs': pair})
    return {'metrics': data['metrics'], 'candidates': audited,
            'seed_rows': {s: data['seed_' + s]['rows'] for s in ('dev', 'heldout')}}


if __name__ == '__main__':
    main()
