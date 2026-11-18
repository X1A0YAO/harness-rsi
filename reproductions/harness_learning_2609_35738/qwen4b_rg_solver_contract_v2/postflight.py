"""Audit current real inference against paired Seed, prior GPU text and CPU replay."""
import json
from statistics import mean

from recheck import HERE, OLD
from common import dump, read

EXEC = HERE / 'execution'


def generations(directory):
    by_task = {}
    for line in (directory/'SOLVER_REQUESTS.jsonl').read_text().splitlines():
        meta = json.loads(line)
        row = read(directory/f'solver_{meta["request"]:03d}_generation.json')
        if row['seed'] != meta['seed']:
            raise RuntimeError('Generation and request seeds differ')
        by_task.setdefault(meta['task_key'], []).append(row)
    return by_task


def trials(row, directory=EXEC):
    return read(directory/'tasks'/(row['task_key']+'.json'))


def tally(pairs):
    return {'pairs': len(pairs), 'improved': sum(p['delta'] > 0 for p in pairs),
            'regressed': sum(p['delta'] < 0 for p in pairs),
            'tied': sum(p['delta'] == 0 for p in pairs),
            'rescued_full_credit': sum(p['seed'] < 1 == p['candidate'] for p in pairs),
            'lost_full_credit': sum(p['candidate'] < 1 == p['seed'] for p in pairs)}


def compare(base, patch, current, prior):
    new, seed = trials(patch), trials(base)
    key = patch['task_key']
    replay = read(OLD/'cpu_contract_replay'/(key+'.json'))
    if new['public_input']['question'] != seed['public_input']['question']:
        raise RuntimeError('Different questions in paired comparison')
    live, ref = current[key], current[base['task_key']]
    use = lambda rows: [(r['seed'], r['prompt_ids'], r['sampling']) for r in rows]
    tokens = lambda rows: [r['completion_ids'] for r in rows]
    content = lambda rows: [r['text'] for r in rows]
    rpc = [r for r in new['events'] if r['kind']=='solver']
    if [e['solver_response'] for e in rpc] != content(live):
        raise RuntimeError('Logged text differs from delivered raw text')
    return {'item':patch['item'], 'candidate_task_key':key, 'seed_task_key':base['task_key'],
            'solver_seed':patch['solver_seed'], 'seed':base['score'], 'candidate':patch['score'],
            'delta':patch['score']-base['score'], 'status':patch['status'], 'error':patch['error'],
            'candidate_reply_shapes':[r['reply']['shape'] for r in rpc],
            'same_model_inputs_as_seed':use(live)==use(ref), 'same_tokens_as_seed':tokens(live)==tokens(ref),
            'same_raw_text_as_seed':content(live)==content(ref),
            'same_tokens_as_prior_gpu':tokens(live)==tokens(prior[key]),
            'prior_gpu_score':replay['as_executed_score'], 'prior_cpu_replay_score':replay.get('score'),
            'agrees_with_prior_cpu_replay':patch['score']==replay.get('score') and patch['status']==replay['status']}


def main():
    report = read(EXEC/'RESULTS.json')
    gate = read(HERE/'CPU_GATE.json')
    end = read(HERE/'EXIT.json')
    if report['status']!='COMPLETE' or end['exit_code']!=0 or not end['model_process_exited']:
        raise RuntimeError('Run is incomplete')
    current, prior = generations(EXEC), generations(OLD/'execution')
    counts = report['telemetry']['counts']
    if counts['model_loads']!=1 or any(counts[key] for key in
            ('proposer_requests','backwards','updates','external_api_calls')):
        raise RuntimeError('GPU budget telemetry inconsistent')
    if report['telemetry']['base_sha256_after'] != read(OLD/'execution/RESULTS.json')['telemetry']['base_sha256_after']:
        raise RuntimeError('Prior frozen model identity differs')
    calls = [r for batch in current.values() for r in batch]
    lengths = {'solver_calls':len(calls), 'input_tokens':sum(len(t['prompt_ids']) for t in calls),
               'new_tokens':sum(len(t['completion_ids']) for t in calls),
               'capped_calls':sum(t['truncated'] for t in calls)}
    if len(current)!=counts['task_executions'] or len(calls)!=counts['solver_requests'] or lengths['new_tokens']!=counts['new_tokens']:
        raise RuntimeError('Generation counts do not match raw telemetry')
    all_pairs = {'dev':[], 'heldout':[]}
    families = {}
    old_metrics = read(OLD/'SUMMARY.json')['families']
    for family, rows in report['families'].items():
        audit = {'metrics':rows['metrics'], 'prior_gpu_metrics':old_metrics[family]['metrics'],
                 'positive_control':{s:{'perfect':r['perfect'], 'total':len(r['rows']),
                                       'mean':r['mean'], 'solver_calls':sum(a['solver_calls'] for a in r['rows'])}
                                     for s,r in gate['positive_controls'][family].items()},
                 'candidates':[]}
        for candidate in rows['candidates']:
            entry = {'key':candidate['key'], 'application_status':candidate['status'], 'pairs':{}}
            for split in ('dev','heldout'):
                if split in candidate:
                    pairs = [compare(a,b,current,prior) for a,b in zip(rows['seed_'+split]['rows'],
                                                                    candidate[split]['rows'], strict=True)]
                    entry['pairs'][split] = pairs
                    all_pairs[split].extend(pairs)
            audit['candidates'].append(entry)
        families[family] = audit
    total_pairs = all_pairs['dev']+all_pairs['heldout']
    same_keys = [key for key,batch in current.items()
                 if [r['completion_ids'] for r in batch] == [r['completion_ids'] for r in prior[key]]]
    heldout = [d['metrics']['heldout'] for d in families.values()]
    summary = {'status':'COMPLETE', 'families':families, 'paired_tally':{s:tally(v) for s,v in all_pairs.items()},
               'paired_same_actual_model_inputs':sum(p['same_model_inputs_as_seed'] for p in total_pairs),
               'paired_same_actual_output_tokens':sum(p['same_tokens_as_seed'] for p in total_pairs),
               'paired_same_actual_raw_text':sum(p['same_raw_text_as_seed'] for p in total_pairs),
               'same_output_tokens_as_prior_gpu_by_task':len(same_keys),
               'agrees_with_prior_cpu_replay_pairs':sum(p['agrees_with_prior_cpu_replay'] for p in total_pairs),
               'total_real_candidate_pairs':len(total_pairs), 'admission':read(EXEC/'ADMISSION.json'),
               'heldout_macro':{k:mean(m[k] for m in heldout) for k in
                 ('seed','mean_official','best_official_oracle','mean_zero_failure')},
               'wall_seconds':end['elapsed_seconds'], 'telemetry':report['telemetry'], 'tokens':lengths}
    dump(HERE/'SUMMARY.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('families','admission')}, indent=2))


if __name__ == '__main__':
    main()
