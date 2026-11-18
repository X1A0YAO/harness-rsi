"""CPU preflight, immutable synthetic task slices and complete mock integration."""
import ast
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from run import (BRANCHES, DEPLOYMENT, ENVIRONMENT, FAMILIES, HERE, PARENT, PREVIOUS, ROOT,
                 UP, UPSTREAM_COMMIT, candidate, configure, evaluate, prompt, split_summary)
from common import digest, dump, read, sha
from local_model import sample, sampling_for


def questions(value):
    if isinstance(value, dict):
        if isinstance(value.get('question'), str):
            yield value['question']
        for value in value.values():
            yield from questions(value)
    elif isinstance(value, list):
        for value in value:
            yield from questions(value)


def prepare_data():
    import reasoning_gym
    previous = [PREVIOUS / 'DATA.json', HERE.parent / 'base_sft_grpo_v1/TRAIN_DATA.json',
                HERE.parent / 'base_sft_grpo_v1/TEST_DATA.json']
    seen = {q for p in previous for q in questions(read(p))}
    data = {}
    for f, family in enumerate(FAMILIES):
        data[family] = {}
        for s, split in enumerate(('dev', 'heldout')):
            seed = 20261118101 + (2*f+s)*100
            ds = reasoning_gym.create_dataset(family, size=2, seed=seed)
            entries = [ds[i] for i in range(2)]
            for entry in entries:
                q = entry['question']
                if q in seen:
                    raise RuntimeError('Partition overlaps another slice or prior run')
                seen.add(q)
            data[family][split] = {'seed': seed, 'entries': entries,
                    'solver_seeds': [500000 + f*10000 + s*1000 + 100*i for i in range(2)]}
    return data


class Mock:
    def __init__(self, data, expect=None):
        self.entry = {e['question']: e['answer'] for splits in data.values()
                      for b in splits.values() for e in b['entries']}
        self.expect = expect
        self.calls = []

    def guard(self):
        pass

    def solver(self, messages, kwargs, seed, key):
        if self.expect:
            assert self.expect in messages[0]['content']
        self.calls.append((key, seed))
        return '<answer>' + str(self.entry[messages[-1]['content']]) + '</answer>'


def smoke(data, receipt_dir):
    import torch
    from task_executor import execute
    parent = PARENT.read_text()
    fixture = ('<<<<<<< SEARCH\nOutput only the answer in the requested format, no extra commentary.\n'
               '=======\nOutput only the answer in the requested format; verify the final result.\n'
               '>>>>>>> REPLACE\n===CHANGE_MANIFEST===\n' + json.dumps({'changes': [
                    {'id': 'c1', 'description': 'Tighten answer guidance', 'predicted_fixes': [], 'risk_tasks': []}]}))
    traces = {}
    with TemporaryDirectory(prefix='rg_cpu_fixture_') as tmp:
        execution = Path(tmp)
        for family in FAMILIES:
            seed_engine = Mock(data)
            seed = evaluate(parent, family, 'dev', 'seed', data, seed_engine, execution)
            assert seed['mean'] == 1 and seed['perfect'] == 2 and len(seed_engine.calls) == 2
            messages = prompt(family, parent, seed, data[family]['dev']['entries'], 2)
            rendered = json.dumps(messages, ensure_ascii=False)
            assert 'proposal 2 of 3' in rendered and 'SEARCH' in rendered
            for row in data[family]['heldout']['entries']:
                assert row['question'] not in '\n'.join(m['content'] for m in messages)
            make = lambda text: candidate(family, parent, {'text': text, 'key': 'fixture', 'truncated': False})
            changed = make(fixture)
            assert changed['status'] == 'ok' and changed['ast_changed']
            patched = Mock(data, 'verify the final result')
            changed['dev'] = evaluate(changed['code'], family, 'dev', 'fixture', data, patched, execution)
            assert changed['dev']['mean'] == 1
            assert [s for _, s in seed_engine.calls] == [s for _, s in patched.calls]
            noop = make('===CHANGE_MANIFEST===\n{"changes":[]}')
            malformed = make('Malformed output')
            assert noop['status'] == 'ok' and noop['explicit_noop'] and not noop['ast_changed']
            assert malformed['status'] == 'parse_err'
            summary = split_summary(seed, [changed, noop, malformed], 'dev')
            assert summary['mean_official'] == 1 and abs(summary['mean_zero_failure'] - 2/3) < 1e-10
            fail = dict(changed, dev={'rows': [dict(changed['dev']['rows'][0], status='runtime_err', score=0.),
                                              changed['dev']['rows'][1]],
                                      'mean': .5, 'runtime_ok': False})
            runtime = split_summary(seed, [fail], 'dev')['slots'][0]
            assert runtime['official'] == .5 and runtime['runtime_errors'] == 1 and not runtime['failed']
            traces[family] = summary
        probe = """
import os
import socket
async def solve(model, question, **kwargs):
    assert not os.path.exists('/mnt/d/Proj/harness-rsi/.git')
    assert not os.path.exists('/mnt/d/Proj/harness-rsi/reproductions/harness_learning_2609_35738/qwen4b_rg_single_step_v1/DATA.json')
    assert os.environ.get('RG_CPU_SENTINEL') is None
    assert not os.path.exists('/dev/nvidia0')
    try:
        socket.create_connection(('192.0.2.1', 80))
    except RuntimeError as exc:
        assert 'denied' in str(exc)
    else:
        raise AssertionError('unexpected networking')
    return {'answer': '<answer>isolated</answer>'}
"""
        e = execute(probe, 'public only', Mock(data), 42, execution / 'tasks', 'isolation')
        assert e['status'] == 'ok' and e['result']['answer'] == '<answer>isolated</answer>', e
        for log in (execution / 'tasks').iterdir():
            if log.is_file():
                (receipt_dir / log.name).write_bytes(log.read_bytes())
    rng = torch.Generator(device='cpu').manual_seed(42)
    s = sampling_for('solver', {'max_tokens': 32768, 'temperature': 0})
    assert s['max_new_tokens'] == 256 and s['presence_penalty'] == 1.5
    logits = torch.tensor([1.5, 1., 0.])
    assert sample(torch, logits, [], rng, s)[0] == 0
    assert sample(torch, logits, [0, 0], rng, s)[0] == 1
    assert torch.equal(logits, torch.tensor([1.5, 1., 0.]))
    return traces


def main():
    configure()
    for source in HERE.glob('*.py'):
        ast.parse(source.read_text(), filename=str(source))
    tree = subprocess.check_output(['git', '-C', str(UP), 'rev-parse', 'HEAD'], text=True).strip()
    if tree != UPSTREAM_COMMIT:
        raise RuntimeError('Unexpected upstream checkout')
    # Match the Windows checkout's core.autocrlf=true and DrvFS mode semantics.
    dirty = subprocess.check_output(['git', '-C', str(UP), '-c', 'core.filemode=false',
                                      '-c', 'core.autocrlf=true', 'status',
                                      '--porcelain', '--untracked-files=no'], text=True)
    if dirty.strip():
        raise RuntimeError('Upstream tracked contents changed')
    import sys
    grader = subprocess.run([sys.executable, str(UP / 'scripts/checks/verify_grader_tree.py'), '--rg-root',
                             str(PREVIOUS / 'vendor/reasoning-gym')], text=True, capture_output=True, timeout=30)
    grader_log = HERE / 'OFFICIAL_GRADER_CHECK.log'
    if grader_log.exists():
        assert grader_log.read_text() == grader.stdout + grader.stderr
    else:
        with grader_log.open('x') as log:
            log.write(grader.stdout + grader.stderr)
    if grader.returncode or 'f953b6aa3fcc3a63' not in grader.stdout:
        raise RuntimeError('Original patched grader verification failed')
    data = prepare_data()
    receipts = HERE / 'cpu_execution_v5'
    receipts.mkdir()
    traces = smoke(data, receipts)
    if (HERE / 'DATA.json').exists():
        assert digest(read(HERE / 'DATA.json')) == digest(data)
    else:
        dump(HERE / 'DATA.json', data)
    dump(HERE / 'CPU_CHECKS_v4.json', {'status': 'PASS', 'partition_unique_items': 8,
         'official_grader_sha16': 'f953b6aa3fcc3a63', 'families': traces,
         'passing_checks': ['syntax', 'upstream identity', 'partition disjointness',
           'official branch prompt', 'SEARCH/REPLACE', 'manifest/no-op/invalid',
           'sandbox GPU/network/secret isolation', 'two graders and paired seeds',
           'failure-slot summary and runtime error score', 'sampling defaults and presence penalty'],
         'model_loads': 0, 'external_api_calls': 0, 'updates': 0})
    files = [DEPLOYMENT, HERE/'DATA.json', HERE/'CPU_CHECKS_v4.json', HERE/'PLAN.md', PARENT,
             *(HERE.glob('*.py')), *(PREVIOUS / n for n in
                 ('common.py','roles.py','objectives.py','semantic_audit.py','experiment.py'))]
    config = {'study': 'adapted Base single-step Reasoning Gym', 'seed': 42,
              'upstream_commit': UPSTREAM_COMMIT, 'reasoning_gym_commit': '21e6d2a9a581b3e11aafe711abfd37402f8482d5',
              'grader_sha16': 'f953b6aa3fcc3a63', 'deployment': read(DEPLOYMENT),
              'branches': BRANCHES, 'proposer_seeds': {'maze': [4251,4252,4253], 'count_primes': [4261,4262,4263]},
              'prompt_environment': ENVIRONMENT,
              'solver_seed_increment_per_subcall': 1, 'solver_calls_per_task': 2,
              'sampling_defaults': {role: sampling_for(role, {}) for role in ('solver','proposer')},
              'sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in files},
              'caps': {'wall_seconds': 1500, 'model_loads': 1, 'proposer_requests': 6,
                       'task_executions': 32, 'solver_requests': 56, 'new_tokens': 20480,
                       'prompt_tokens': 6144, 'backwards': 0, 'updates': 0, 'external_api_calls': 0}}
    dump(HERE / 'CONFIG_v4.json', config)
    print('CPU checks passed; 8 frozen items; no CUDA model or external API.', flush=True)


if __name__ == '__main__':
    main()
