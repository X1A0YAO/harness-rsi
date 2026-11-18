"""Adapted single-step Reasoning Gym Base evaluation. No training."""
import json
import os
import sys
import time
import traceback
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'adapted_grpo_rloo_v1'
sys.path.insert(0, str(PREVIOUS))

from common import ROOT, UP, append, digest, dump, read, sha
from local_model import LocalModel, sampling_for
from task_executor import execute

FAMILIES = ('maze', 'count_primes')
BRANCHES = 3
ENVIRONMENT = {'HARNESS_CONTEXT_V3': '1', 'HARNESS_PROMPT_PROFILE': 'pinned_v1',
               'HARNESS_EVIDENCE_INCLUDE_QUESTIONS': '1', 'HF_HUB_OFFLINE': '1',
               'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_IMPLICIT_TOKEN': '1',
               'HARNESS_EDIT_STRIP_THINK': '0', 'HARNESS_EDIT_DEDUP_BLOCKS': '0'}
UPSTREAM_COMMIT = '13946cdeb24057cb3fcdb95c62c6faec642679c7'
PARENT = UP / 'harness_evolve/seeds/reasoning_gym_baseline.py'
DEPLOYMENT = ROOT / 'deployments/ACTIVE_MODEL.json'


def configure():
    for key in tuple(os.environ):
        if key.startswith(('HARNESS_', 'HE_RL_')):
            del os.environ[key]
    os.environ.update(ENVIRONMENT)
    from harness_evolve.utils import rg_patches
    rg_patches.apply()


def grade(dataset, entry, outcome):
    from reasoning_gym.utils import extract_answer
    raw = outcome.get('result', {}).get('answer', '')
    if not isinstance(raw, str):
        raw = ''
    tagged = extract_answer(raw)
    score = float(dataset.score_answer(tagged if tagged is not None else raw, entry)) if outcome['status'] == 'ok' else 0.
    if not 0 <= score <= 1:
        raise RuntimeError('Grader returned an out-of-range score')
    return {'score': score, 'tagged': tagged is not None, 'answer': raw,
            'scorer_input': tagged if tagged is not None else raw, 'status': outcome['status'],
            'solver_calls': outcome['calls']}


def evaluate(code, family, split, condition, data, engine, out):
    import reasoning_gym
    block = data[family][split]
    rows = []
    dataset = reasoning_gym.create_dataset(family, seed=block['seed'], size=len(block['entries']))
    for i, entry in enumerate(block['entries']):
        key = f'{family}_{split}_{condition}_{i}'
        outcome = execute(code, entry['question'], engine, block['solver_seeds'][i], out / 'tasks', key)
        row = grade(dataset, entry, outcome)
        row.update(task_key=key, item=i, solver_seed=block['solver_seeds'][i])
        rows.append(row)
        append(out / 'SCORES.jsonl', row)
        if condition == 'seed' and (row['status'] != 'ok' or row['solver_calls'] != 1):
            raise RuntimeError('Original Seed harness execution failed')
    return {'rows': rows, 'mean': mean(r['score'] for r in rows),
            'perfect': sum(r['score'] == 1 for r in rows),
            'runtime_ok': all(r['status'] == 'ok' for r in rows)}


def prompt(family, parent, feedback, entries, index):
    from harness_evolve.evolve import StructuredProposer
    lines = ['Public execution feedback on the Seed harness (dev split).',
             f'Full-credit answers: {feedback["perfect"]}/{len(entries)}.']
    for i, (row, entry) in enumerate(zip(feedback['rows'], entries)):
        lines.append(f'### Dev item {i + 1}\nQuestion:\n{entry["question"]}\n'
                     f'Seed Solver output:\n{row["answer"]}\nPatched grader score: {row["score"]}')
    system, user = StructuredProposer._propose_prompts(
        None, True, '\n\n'.join(lines), 'H001', {'score_primary': feedback['mean']},
        family, {'size': len(entries), 'thinking': False, 'eval_k': 1, 'scoring_mode': 'raw'},
        parent, index, BRANCHES)
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def candidate(family, parent, generation):
    from experiment import realise
    from harness_evolve.utils.validator import validate_harness
    from semantic_audit import normalized
    parsed, status, detail = realise(generation['text'], parent)
    code = parsed.candidate_code
    if status == 'ok':
        valid, errors = validate_harness(code, family)
        if not valid:
            status, detail = 'contract_reject', errors
    return {'key': generation['key'], 'family': family, 'status': status,
            'parse_errors': parsed.errors, 'detail': detail, 'code': code,
            'manifest': parsed.manifest, 'n_blocks': parsed.n_blocks,
            'explicit_noop': parsed.explicit_noop, 'truncated': generation['truncated'],
            'ast_changed': status == 'ok' and normalized(code) != normalized(parent)}


def split_summary(base, rows, split):
    slots = []
    for row in rows:
        evaluation = row.get(split)
        failed = row['status'] != 'ok'
        raw = None if evaluation is None else evaluation['mean']
        if not failed and not row['explicit_noop'] and evaluation is None:
            raise RuntimeError('Missing evaluation for a valid candidate')
        official = base['mean'] if failed or row['explicit_noop'] else raw
        zero_failure = 0. if failed else official
        paired = [] if evaluation is None else [
            {'item': old['item'], 'seed_score': old['score'], 'candidate_score': new['score'],
             'delta': new['score'] - old['score']}
            for old, new in zip(base['rows'], evaluation['rows'])]
        slots.append({'key': row['key'], 'failed': failed, 'raw': raw, 'official': official,
                      'runtime_errors': 0 if evaluation is None else
                          sum(r['status'] != 'ok' for r in evaluation['rows']),
                      'zero_failure': zero_failure, 'paired': paired})
    return {'seed': base['mean'], 'seed_perfect': base['perfect'], 'slots': slots,
            'mean_official': mean(r['official'] for r in slots),
            'best_official_oracle': max(r['official'] for r in slots),
            'mean_zero_failure': mean(r['zero_failure'] for r in slots),
            'mean_delta_official': mean(r['official'] for r in slots) - base['mean']}


def run(engine, parent, cfg, data, out):
    feedback, results = {}, {}
    # Seal all candidates and their dev scores before the first held-out execution.
    for family in FAMILIES:
        print(f'{family}: Seed dev', flush=True)
        feedback[family] = evaluate(parent, family, 'dev', 'seed', data, engine, out)
        rows = []
        for index, seed in enumerate(cfg['proposer_seeds'][family], 1):
            key = f'{family}_branch_{index}'
            messages = prompt(family, parent, feedback[family], data[family]['dev']['entries'], index)
            generation = engine.generate(messages, 'proposer', seed, key, sampling_for('proposer', {}))
            row = candidate(family, parent, generation)
            rows.append(row)
            dump(out / (key + '_candidate.json'), row)
            print(f'{key}: {row["status"]}, AST changed={row["ast_changed"]}, '
                  f'{len(generation["completion_ids"])} generated tokens', flush=True)
        for row in rows:
            if row['status'] == 'ok' and not row['explicit_noop']:
                row['dev'] = evaluate(row['code'], family, 'dev', row['key'], data, engine, out)
        results[family] = {'candidates': rows, 'seed_dev': feedback[family]}
    dump(out / 'SEALED_BEFORE_HELDOUT.json', results)
    for family in FAMILIES:
        print(f'{family}: independent scoring', flush=True)
        result = results[family]
        base = evaluate(parent, family, 'heldout', 'seed', data, engine, out)
        result['seed_heldout'] = base
        for row in result['candidates']:
            if row['status'] == 'ok' and not row['explicit_noop']:
                row['heldout'] = evaluate(row['code'], family, 'heldout', row['key'], data, engine, out)
        result['metrics'] = {split: split_summary(result['seed_' + split], result['candidates'], split)
                             for split in ('dev', 'heldout')}
    return results


def main():
    start = time.monotonic()
    cfg = read(HERE / 'CONFIG_v4.json')
    for file, expected in cfg['sha256'].items():
        if sha(ROOT / file) != expected:
            raise RuntimeError('Frozen input changed: ' + file)
    if read(HERE / 'CPU_CHECKS_v4.json')['status'] != 'PASS':
        raise RuntimeError('CPU gate missing')
    configure()
    out = HERE / 'execution'
    out.mkdir()
    engine = None
    try:
        engine = LocalModel(out, cfg)
        results = run(engine, PARENT.read_text(), cfg, read(HERE / 'DATA.json'), out)
        telemetry = engine.final()
        dump(out / 'RESULTS.json', {'status': 'COMPLETE', 'families': results,
             'telemetry': telemetry, 'elapsed_seconds': time.monotonic() - start})
        print(json.dumps(telemetry), flush=True)
    except Exception:
        dump(out / 'FAILURE.json', {'traceback': traceback.format_exc(),
             'counts': engine.count if engine else None, 'elapsed_seconds': time.monotonic() - start})
        raise


if __name__ == '__main__':
    main()
