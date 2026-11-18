"""Run CPU gates, then repeat the frozen single-step candidate comparison."""
import argparse
import ast
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'qwen4b_rg_single_step_v1'
PREVIOUS = HERE.parent / 'adapted_grpo_rloo_v1'
sys.path[:0] = [str(PREVIOUS), str(OLD)]

from common import ROOT, UP, append, dump, read, sha
from fixed_tools import COUNT_PRIMES, MAZE
from local_model import LocalModel, sampling_for
from run import FAMILIES, PARENT, candidate, configure, split_summary
from solver_contract import reply, validate_request
from trial import execute, grade


def frozen():
    cfg = read(OLD / 'CONFIG_v4.json')
    for rel, want in cfg['sha256'].items():
        if sha(ROOT / rel) != want:
            raise RuntimeError('Previous frozen input changed: ' + rel)
    evidence = read(OLD / 'publication/EVIDENCE_MANIFEST.json')['members']
    original = ['execution/SEALED_BEFORE_HELDOUT.json', 'CONTRACT_REPLAY.json']
    for family in FAMILIES:
        for i in range(1, 4):
            original.extend(f'execution/{family}_branch_{i}_{kind}.json'
                            for kind in ('generation', 'candidate'))
    for rel in original:
        if sha(OLD / rel) != evidence[rel]['sha256']:
            raise RuntimeError('Prior evidence changed relative to GitHub archive: ' + rel)
    data = read(OLD / 'DATA.json')
    sealed = read(OLD / 'execution/SEALED_BEFORE_HELDOUT.json')
    parent = PARENT.read_text()
    rows = {}
    for family in FAMILIES:
        rows[family] = []
        for i, old in enumerate(sealed[family]['candidates'], 1):
            key = f'{family}_branch_{i}'
            prefix = OLD / 'execution' / key
            saved = read(Path(str(prefix) + '_candidate.json'))
            gen = read(Path(str(prefix) + '_generation.json'))
            reviewed = candidate(family, parent, gen)
            if gen['key'] != key or reviewed != saved or any(old[k] != v for k,v in saved.items()):
                raise RuntimeError('Candidate is not identical to sealed patch: ' + key)
            rows[family].append(saved)
    if sum(len(r) for r in rows.values()) != 6:
        raise RuntimeError('Frozen six-slot roster changed')
    return cfg, data, rows, parent


def evaluate(code, family, split, condition, data, engine, out):
    import reasoning_gym
    block = data[family][split]
    dataset = reasoning_gym.create_dataset(family, seed=block['seed'], size=len(block['entries']))
    records = []
    for i, entry in enumerate(block['entries']):
        key = f'{family}_{split}_{condition}_{i}'
        seed = block['solver_seeds'][i]
        verdict = execute(code, entry['question'], engine, seed, out/'tasks', key)
        row = grade(dataset, entry, verdict)
        row.update(task_key=key, item=i, solver_seed=seed, family=family, split=split, condition=condition)
        append(out/'SCORES.jsonl', row)
        records.append(row)
    return {'rows': records, 'mean': mean(r['score'] for r in records),
            'perfect': sum(r['score'] == 1. for r in records),
            'runtime_ok': all(r['status'] == 'ok' for r in records)}


class CPU:
    def __init__(self, answer=None):
        self.answer = answer
        self.tasks = 0
        self.calls = 0

    def guard(self):
        pass

    def task(self, key):
        self.tasks += 1

    def completion(self, messages, kwargs, seed, key):
        if self.answer is None:
            raise RuntimeError('Deterministic positive control tried to call Solver')
        self.calls += 1
        return {'key': f'cpu_mock_{self.calls}', 'text': self.answer, 'prompt_ids': [1,2],
                'completion_ids': [3,4,5], 'truncated': False}


class GPU(LocalModel):
    def completion(self, messages, kwargs, seed, key):
        index = self.count['solver_requests'] + 1
        append(self.out/'SOLVER_REQUESTS.jsonl',
               {'task_key': key, 'request': index, 'seed': seed, 'requested_kwargs': kwargs})
        return self.generate(messages, 'solver', seed, f'solver_{index:03d}',
                             sampling_for('solver', kwargs))


def cpu_gate(out, cfg, data, candidates, parent):
    import reasoning_gym
    from harness_evolve.utils.validator import validate_harness

    stamp = subprocess.run([sys.executable, str(UP/'scripts/checks/verify_grader_tree.py'),
              '--rg-root', str(PREVIOUS/'vendor/reasoning-gym')], capture_output=True, text=True, timeout=30)
    (out/'OFFICIAL_GRADER_CHECK.log').write_text(stamp.stdout + stamp.stderr)
    tree = subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git','-C',str(UP), '-c','core.filemode=false',
                 '-c','core.autocrlf=true','status','--porcelain','--untracked-files=no'], text=True)
    assert stamp.returncode == 0 and cfg['grader_sha16'] in stamp.stdout
    assert tree == cfg['upstream_commit'] and not dirty.strip()
    for source in HERE.glob('*.py'):
        ast.parse(source.read_text(), filename=str(source))

    family = 'maze'
    block = data[family]['dev']
    ds = reasoning_gym.create_dataset(family, seed=block['seed'], size=len(block['entries']))
    entry = block['entries'][0]
    expected = '<answer>' + str(entry['answer']) + '</answer>'
    e = CPU(expected)
    usage = {'prompt_tokens':2, 'completion_tokens':3, 'total_tokens':5}
    gen = e.completion([], {}, 42, 'formatter')
    msg = {'role':'assistant', 'content':expected, 'usage':usage, 'finish_reason':'stop'}
    assert reply([], {}, gen) == {'shape':'text', 'value':expected}
    assert reply([], {'return_message':True}, gen) == {'shape':'message','value':msg}
    assert reply([], {'return_reasoning':True}, gen)['value'] == (expected,None,usage)
    assert reply([], {'return_message':True, 'return_reasoning':True}, gen)['value'] == msg
    assert reply([], {'return_message':True}, dict(gen,truncated=True))['value']['finish_reason'] == 'length'
    for kwargs in ({'tools': []}, {'min_p': .1}, {'thinking': True}):
        try:
            validate_request(kwargs)
        except ValueError:
            continue
        raise AssertionError('Unsupported request was accepted')

    fixture = f"""from harness_evolve.llm import llm_acall
async def solve(model, question, **kwargs):
    result = await llm_acall(model=model, messages=[{{'role':'user', 'content':question}}],
                            return_message=True, return_reasoning=True)
    assert result == {msg!r}, result
    return {{'answer':result['content'], 'traces':{{'checked_message':result}}}}
"""
    receipt = {}
    for key, code in [('ordinary_text', parent), ('assistant_object', fixture),
                      ('maze_object_as_answer', candidates['maze'][0]['code']),
                      ('maze_nonexistent_nesting', candidates['maze'][1]['code'])]:
        raw = execute(code, entry['question'], e, block['solver_seeds'][0], out/'tasks', key)
        result = grade(ds, entry, raw)
        receipt[key] = result
    assert receipt['ordinary_text']['score'] == receipt['assistant_object']['score'] == 1
    assert receipt['ordinary_text']['answer'] == receipt['assistant_object']['answer'] == expected
    assert receipt['maze_object_as_answer']['status'] == 'grader_type_error'
    assert receipt['maze_object_as_answer']['answer'] == msg
    assert receipt['maze_nonexistent_nesting']['status'] == 'runtime_err'
    assert receipt['maze_nonexistent_nesting']['error'] == "KeyError('message')"

    # Positive controls receive the exact same public input as a model-dependent candidate.
    controls = {}
    pure = CPU()
    for family, code in [('maze', MAZE), ('count_primes', COUNT_PRIMES)]:
        checked, detail = validate_harness(code, family)
        assert checked, detail
        controls[family] = {split: evaluate(code, family, split, 'positive', data, pure, out)
                            for split in ('dev','heldout')}
    assert pure.tasks == 8 and pure.calls == 0
    assert all(r['perfect'] == 2 and r['runtime_ok'] for f in controls.values() for r in f.values())
    return {'status':'PASS', 'contract':receipt, 'positive_controls':controls,
            'positive_control_task_executions':pure.tasks, 'positive_control_solver_calls':pure.calls,
            'actual_cpu_chain_mock_requests':e.calls - 1, 'model_loads':0, 'updates':0}


def gpu_comparison(engine, out, data, candidates, parent):
    families = {family: {'candidates':candidates[family]} for family in FAMILIES}
    for split in ('dev','heldout'):
        for family, result in families.items():
            print(f'{family} {split}: Seed', flush=True)
            base = evaluate(parent, family, split, 'seed', data, engine, out)
            if not base['runtime_ok'] or any(x['solver_calls'] != 1 for x in base['rows']):
                raise RuntimeError('Seed chain failed')
            result['seed_'+split] = base
            for row in result['candidates']:
                if row['status'] == 'ok' and not row['explicit_noop']:
                    ev = evaluate(row['code'], family, split, row['key'], data, engine, out)
                    row[split] = ev
                    print(f'{row["key"]} {split}: {ev["mean"]:.3f}', flush=True)
    for result in families.values():
        result['metrics'] = {split: split_summary(result['seed_'+split], result['candidates'], split)
                             for split in ('dev','heldout')}
    return families


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', metavar='RECEIPT_DIR')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if bool(args.cpu) == args.gpu:
        parser.error('Select exactly one stage')
    configure()
    cfg, data, rows, parent = frozen()
    # No proposal generation. The prior maximums remain in force for model-side work.
    cfg['caps']['proposer_requests'] = 0
    inputs = {str(p.relative_to(ROOT)):sha(p) for p in
              [*sorted(HERE.glob('*.py')), HERE/'PLAN.md', PREVIOUS/'fixed_tools.py',
               OLD/'CONFIG_v4.json', OLD/'publication/EVIDENCE_MANIFEST.json']}
    if args.cpu:
        out = HERE / args.cpu
        if out.parent != HERE:
            raise RuntimeError('CPU receipt must be a direct child of this experiment')
        out.mkdir()
        result = cpu_gate(out, cfg, data, rows, parent)
        result['inputs_sha256'] = inputs
        result['caps'] = cfg['caps']
        result['source_candidates'] = {k:[(r['key'],r['status']) for r in v] for k,v in rows.items()}
        dump(HERE/'CPU_GATE.json', result)
        print('CPU gate PASS: upstream shapes, real Harness RPC and grading, positives 8/8.', flush=True)
        return
    gate = read(HERE/'CPU_GATE.json')
    if gate['status'] != 'PASS' or gate['inputs_sha256'] != inputs or gate['caps'] != cfg['caps']:
        raise RuntimeError('CPU gate differs from frozen GPU inputs')
    out = HERE / 'execution'
    out.mkdir()
    start = time.monotonic()
    engine = None
    try:
        engine = GPU(out, cfg)
        families = gpu_comparison(engine, out, data, rows, parent)
        telemetry = engine.final()
        dump(out/'RESULTS.json', {'status':'COMPLETE', 'families':families, 'telemetry':telemetry,
                                  'worker_elapsed_s':time.monotonic()-start})
        print(json.dumps(telemetry), flush=True)
    except Exception:
        dump(out/'FAILURE.json', {'traceback':traceback.format_exc(),
             'counts':engine.count if engine is not None else None})
        raise


if __name__ == '__main__':
    main()
