"""Trace the same candidate paths with saved RPC replies and zero model requests."""
import json
import subprocess

from feedback_run import HERE, FIXED
from common import dump, read
from task_executor import sandbox_command


def worker_source():
    text=(FIXED/'harness_child.py').read_text()
    start="                result=asyncio.run(candidate.solve('local/frozen-qwen3-4b',request['question'],thinking=False))"
    trace="""                from collections import Counter
                lines = Counter()
                dynamic = Counter()
                def track(frame, kind, arg):
                    if frame.f_code.co_filename == candidate.__file__:
                        if kind == 'line':
                            lines[frame.f_lineno] += 1
                        return track
                    caller = frame.f_back
                    if (frame.f_code.co_filename == '<string>' and caller is not None and
                            (frame.f_globals is candidate.__dict__ or
                             caller.f_code.co_filename == candidate.__file__ or
                             caller.f_code in (guarded_exec.__code__, guarded_eval.__code__))):
                        if kind == 'line':
                            dynamic[frame.f_lineno] += 1
                        return track
                    return None
                sys.settrace(track)
                try:
                    result=asyncio.run(candidate.solve('local/frozen-qwen3-4b',request['question'],thinking=False))
                finally:
                    sys.settrace(None)
                    emit({'kind':'executed_lines','lines':dict(lines),'dynamic':dict(dynamic)})"""
    if text.count(start)!=1:
        raise RuntimeError('Fixed worker source no longer matches trace instrumentation')
    return text.replace(start,trace)


def trace_task(worker, code, task_file, destination):
    frozen=read(task_file)
    old=[e for e in frozen['events'] if e['kind']=='solver']
    if frozen['verdict'] is None or any('reply' not in e for e in old):
        return {'status':'UNAVAILABLE','reason':'unsupported surface or incomplete recorded request'}
    payload={'code':code,'question':frozen['public_input']['question'],'timeout_s':30}
    request=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in (payload,*(e['reply'] for e in old)))
    env=dict(PATH='/usr/bin', LANG='C.UTF-8', CUDA_VISIBLE_DEVICES='', PYTHONHASHSEED='0',
             PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
             HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    cmd=sandbox_command(env)
    cmd[cmd.index('/task/harness_child.py')-1]=str(worker)
    with (destination/(task_file.stem+'.stderr')).open('x') as stderr:
        replay=subprocess.run(cmd,input=request,stdout=subprocess.PIPE,stderr=stderr,
                              text=True,timeout=37,encoding='utf-8')
    events=[json.loads(line[5:]) for line in replay.stdout.splitlines() if line.startswith('@RPC@')]
    actual=[e for e in events if e['kind']=='solver']
    outcome=[e for e in events if e['kind']=='result']
    trace=[e for e in events if e['kind']=='executed_lines']
    fields=('status','error','result','calls')
    good=(replay.returncode==0 and len(outcome)==1
          and all(outcome[0].get(f)==frozen['verdict'].get(f) for f in fields)
          and [(x['messages'],x['kwargs']) for x in actual] == [(x['messages'],x['kwargs']) for x in old])
    return {'status':'MATCH' if good else 'DIVERGED','events':events,'child_returncode':replay.returncode,
            'executed_lines':trace[0]['lines'] if good and trace else {},
            'dynamic_string_line_counts':trace[0]['dynamic'] if good and trace else {}}


def main():
    out=HERE/'cpu_path_replay_v2'
    out.mkdir()
    worker=out/'worker.py'
    worker.write_text(worker_source(),encoding='utf-8')
    a=read(FIXED/'execution/RESULTS.json')['families']
    b=read(HERE/'execution/RESULTS.json')['B']
    report={}
    for arm,data,execution in [('A',a,FIXED/'execution'),('B',b,HERE/'execution')]:
        for family, rows in data.items():
            for branch in rows['candidates']:
                candidate_key=f'{arm}/{branch["key"]}'
                report[candidate_key]={}
                for split in ('dev','heldout'):
                    for item in branch.get(split,{}).get('rows',[]):
                        task=item['task_key']
                        detail=trace_task(worker,branch['code'],execution/'tasks'/(task+'.json'),out)
                        dump(out/(task+'.json'),detail)
                        report[candidate_key][task]={k:detail[k] for k in
                          ('status','executed_lines','dynamic_string_line_counts') if k in detail}
    dump(HERE/'PATH_AUDIT_v2.json',{'zero_gpu_calls':True,'traces':report})
    print(json.dumps({k:{'trials':len(v),'matched':sum(r['status']=='MATCH' for r in v.values())}
                     for k,v in report.items()},indent=2))


if __name__=='__main__':
    main()
