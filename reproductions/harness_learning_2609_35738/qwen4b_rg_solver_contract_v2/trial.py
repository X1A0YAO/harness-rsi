"""Use the existing Bubblewrap boundary with the corrected RPC reply schema."""
import json
import os
import selectors
import signal
import subprocess
import time
from pathlib import Path

from common import dump, digest
from solver_contract import reply, validate_request
from task_executor import sandbox_command

HERE = Path(__file__).resolve().parent


def execute(code, question, engine, seed, out, key, timeout=120):
    engine.task(key)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(PATH='/usr/bin', LANG='C.UTF-8', CUDA_VISIBLE_DEVICES='',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONHASHSEED='0',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    cmd = sandbox_command(env)
    mounted = cmd.index('/task/harness_child.py')
    cmd[mounted - 1] = str(HERE / 'harness_child.py')
    start = time.monotonic()
    deadline = start + timeout + 5
    events = []
    result = None
    with (out / (key + '.stderr')).open('x') as err, selectors.DefaultSelector() as selector:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                text=True, bufsize=1, env=env, start_new_session=True)
        try:
            proc.stdin.write(json.dumps({'code': code, 'question': question, 'timeout_s': timeout}) + '\n')
            proc.stdin.flush()
            selector.register(proc.stdout, selectors.EVENT_READ)
            while time.monotonic() < deadline:
                engine.guard()
                if not selector.select(max(0., min(1., deadline - time.monotonic()))):
                    continue
                line = proc.stdout.readline()
                if not line:
                    break
                if not line.startswith('@RPC@'):
                    raise RuntimeError('Malformed executor RPC')
                event = json.loads(line[5:])
                events.append(event)
                if event['kind'] == 'result':
                    result = event
                    break
                if event['kind'] != 'solver':
                    raise RuntimeError('Unknown executor RPC event')
                kwargs = event['kwargs']
                validate_request(kwargs)
                event['seed'] = seed + len(events) - 1
                generation = engine.completion(event['messages'], kwargs, event['seed'], key)
                payload = reply(event['messages'], kwargs, generation)
                event.update(solver_response=generation['text'], reply=payload,
                             generation_key=generation['key'], sampling=generation.get('sampling'))
                proc.stdin.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + '\n')
                proc.stdin.flush()
            if result is None:
                raise RuntimeError('Executor infrastructure timeout or EOF: ' + key)
            if proc.wait(timeout=2) != 0:
                raise RuntimeError('Executor infrastructure exit: ' + key)
            return result
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=2)
            dump(out / (key + '.json'), {'public_input': {'code_sha256': digest(code), 'question': question},
                 'events': events, 'verdict': result, 'elapsed_s': time.monotonic()-start,
                 'child_returncode': proc.returncode})


def grade(dataset, entry, verdict):
    from reasoning_gym.utils import extract_answer

    raw = verdict.get('result', {}).get('answer')
    score, tagged, scorer_input, status = 0., None, None, verdict['status']
    grader_error = None
    if status == 'ok':
        try:
            text = '' if raw is None else raw
            tagged = extract_answer(text)
            scorer_input = tagged if tagged is not None else text
            score = float(dataset.score_answer(answer=scorer_input, entry=entry))
        except TypeError as exc:
            if raw is None or isinstance(raw, str):
                raise
            # Pinned evaluator treats a type error in extract_answer as a zero-score crash.
            status, grader_error = 'grader_type_error', str(exc)
    if not 0 <= score <= 1:
        raise RuntimeError('Grader score out of range')
    return {'score': score, 'status': status, 'tagged': tagged is not None,
            'answer': raw, 'scorer_input': scorer_input, 'error': grader_error or verdict.get('error'),
            'solver_calls': verdict['calls']}
