"""CPU replay of saved completions under upstream's answer/assistant-message shapes."""
import json
import subprocess
from statistics import mean

from run import HERE, configure, grade, split_summary
from common import dump, read
from task_executor import sandbox_command

EXEC = HERE / 'execution'
API_KEYS = {'temperature','max_tokens','top_p','top_k','presence_penalty','min_p','thinking',
            'return_message','return_reasoning','timeout'}


def response(request):
    generation = read(EXEC / f'solver_{request:03d}_generation.json')
    if generation['key'] != f'solver_{request:03d}':
        raise RuntimeError('Completion lookup changed')
    n, m = len(generation['prompt_ids']), len(generation['completion_ids'])
    return {'content': generation['text'], 'finish_reason': 'length' if generation['truncated'] else 'stop',
            'usage': {'prompt_tokens': n, 'completion_tokens': m, 'total_tokens': n+m}}


def worker_source():
    original = (HERE / 'harness_child.py').read_text()
    old = """        if set(response)!={'content'} or not isinstance(response['content'],str):raise RuntimeError('Invalid local Solver response')
        return response['content']"""
    new = """        content = response['content']
        if kw.get('return_message'):
            return {'role':'assistant','content':content,'usage':response['usage'],
                    'finish_reason':response['finish_reason']}
        if kw.get('return_reasoning'):
            return content, None, response['usage']
        return content"""
    if original.count(old) != 1:
        raise RuntimeError('Frozen worker source changed; cannot replay')
    return original.replace(old, new)


def replay(worker, code, key, item, dataset, frozen, replies, out):
    events = [r for r in frozen['events'] if r['kind'] == 'solver']
    unsupported = sorted({k for e in events for k in e['kwargs'] if k not in API_KEYS})
    unsupported += ['min_p is nonzero'] if any(e['kwargs'].get('min_p', 0) for e in events) else []
    unsupported += ['thinking is enabled'] if any(e['kwargs'].get('thinking') for e in events) else []
    if unsupported:
        return {'task_key': key, 'status': 'UNSUPPORTED_REQUEST_FIELDS', 'detail': unsupported}
    if len(events) != len(replies) or any(e['solver_response'] != r['content'] for e,r in zip(events,replies)):
        raise RuntimeError('Recorded Solver request and response IDs differ')
    env = {'PATH':'/usr/bin','LANG':'C.UTF-8','CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1',
           'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    cmd = sandbox_command(env)
    cmd[cmd.index(str(HERE/'harness_child.py'))] = str(worker)
    request = {'code': code, 'question': item['question'], 'timeout_s': 20}
    stdin = '\n'.join(json.dumps(d) for d in [request, *replies])+'\n'
    p = subprocess.run(cmd, input=stdin, text=True, capture_output=True, timeout=25)
    (out / (key+'.stderr')).write_text(p.stderr)
    if p.returncode != 0:
        raise RuntimeError('Replay worker failed: ' + key)
    fresh = [json.loads(line[5:]) for line in p.stdout.splitlines() if line.startswith('@RPC@')]
    fresh_calls = [e for e in fresh if e['kind']=='solver']
    param = lambda e: (e['messages'],e['kwargs'])
    if [param(e) for e in fresh_calls] != [param(e) for e in events]:
        return {'task_key': key, 'status': 'CHANGED_SOLVER_REQUESTS', 'events': fresh}
    terminal = fresh[-1]
    answer = terminal.get('result', {}).get('answer')
    if terminal['status']=='ok' and answer is not None and not isinstance(answer,str):
        from reasoning_gym.utils import extract_answer
        try:
            extract_answer(answer)
        except TypeError:
            pass
        else:
            raise RuntimeError('Pinned grader unexpectedly accepted a non-text answer')
        # The upstream evaluator catches this trial exception and assigns zero.
        verdict = {'score': 0., 'status': 'grader_type_error', 'solver_calls': len(events)}
    else:
        verdict = grade(dataset, item, terminal)
    verdict.update(task_key=key, replay_rows=fresh)
    return verdict


def main():
    configure()
    import reasoning_gym
    results, data = read(EXEC/'RESULTS.json'), read(HERE/'DATA.json')
    requests = {}
    for line in (EXEC/'SOLVER_REQUESTS.jsonl').read_text().splitlines():
        item = json.loads(line)
        requests.setdefault(item['task_key'], []).append(item['request'])
    out = HERE / 'cpu_contract_replay'
    out.mkdir()
    worker = out / 'worker.py'
    worker.write_text(worker_source())
    combined = {}
    for family, rr in results['families'].items():
        combined[family] = {}
        for split in ('dev','heldout'):
            block = data[family][split]
            ds = reasoning_gym.create_dataset(family, seed=block['seed'], size=len(block['entries']))
            rows = []
            for candidate in rr['candidates']:
                if split not in candidate:
                    rows.append(candidate)
                    continue
                copied, pair = candidate.copy(), []
                for original, item in zip(candidate[split]['rows'], block['entries']):
                    key = original['task_key']
                    frozen = read(EXEC/'tasks'/(key+'.json'))
                    verdict = replay(worker, candidate['code'], key, item, ds, frozen,
                                     [response(i) for i in requests.get(key, [])], out)
                    verdict.update(item=original['item'], as_executed_score=original['score'])
                    dump(out/(key+'.json'), verdict)
                    pair.append(verdict)
                copied[split] = {'rows': pair}
                if all('score' in v for v in pair):
                    copied[split]['mean'] = mean(v['score'] for v in pair)
                rows.append(copied)
            if all(split not in r or 'mean' in r[split] for r in rows):
                combined[family][split] = split_summary(rr['seed_'+split], rows, split)
            else:
                combined[family][split] = {'status':'PARTIALLY_IDENTIFIED', 'candidate_replays':[
                    {'key':r['key'], 'rows':r.get(split,{}).get('rows',[])} for r in rows]}
    dump(HERE/'CONTRACT_REPLAY.json', {'families':combined, 'model_loads':0,'new_requests':0,'updates':0,
         'scope':'Saved text replay for content, return_message and return_reasoning; no new Solver output.'})
    for family, splits in combined.items():
        print(family, {s: {k:v for k,v in vals.items() if k not in ('candidate_replays','slots')}
                       for s,vals in splits.items()})


if __name__ == '__main__':
    main()
