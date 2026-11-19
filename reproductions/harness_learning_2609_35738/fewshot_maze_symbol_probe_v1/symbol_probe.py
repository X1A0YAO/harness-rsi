"""Human symbol-only intervention and offline replay of the two archived tasks."""
import json
from difflib import unified_diff
from pathlib import Path
import subprocess
import sys
from time import monotonic

HERE=Path(__file__).resolve().parent
MOVE=HERE.parent/'fewshot_maze_manifest_move_v1'
sys.path.insert(0,str(MOVE))
from diagnose import (BOOT,UP,PREVIOUS,inputs,verified_artifact,candidate,cache_for,OfflineCache,
                      MissingCache,replay_prefix,worker_source,trace_task,observed_bfs,
                      execute,grade,hash_bytes)
from common import read,dump,sha


def change_symbols(code,seed):
    def replace(old,new,count=1):
        nonlocal code
        if code.count(old)!=count:
            raise RuntimeError(f'Unexpected source for {seed}: {old!r}')
        code=code.replace(old,new)

    replace('_parse_grid(question: str)', '_parse_grid(question: str, start_symbol: str, end_symbol: str)')
    replace("cell == 'S'",'cell == start_symbol')
    replace("cell == 'i' or cell == 'f'",'cell == end_symbol')
    replace("end: tuple[int, int]) -> int:", "end: tuple[int, int], wall: str) -> int:")
    replace("'Z'",'wall',3 if seed==4301 else 1)
    replace('    grid, start, end = _parse_grid(question)\n',
            '    start_symbol, end_symbol = re.search(\n'
            '        r"^Navigate from \'([^\\n])\' \\(start\\) to \'([^\\n])\' \\(goal\\):", question, re.M\n'
            '    ).groups()\n'
            '    wall = re.search(r"^Legend: \'([^\\n])\' = Wall\\b", question, re.M).group(1)\n'
            '    grid, start, end = _parse_grid(question, start_symbol, end_symbol)\n')
    replace('_bfs(grid, start, end)','_bfs(grid, start, end, wall)')
    return code


def realize(parent,patched,seed):
    manifest={'changes':[{'id':'symbols','type':'improvement',
        'description':'Read start, goal and wall symbols from the question; preserve all existing comparisons.',
        'failure_pattern':'Hardcoded symbols are used instead of the public legend.',
        'predicted_fixes':[],'risk_tasks':[]}]}
    wire='<<<<<<< SEARCH\n'+parent.removesuffix('\n')+'\n=======\n'+patched.removesuffix('\n')+(
        '\n>>>>>>> REPLACE\n===CHANGE_MANIFEST===\n'+json.dumps(manifest))
    row=candidate('maze',parent,{'key':f'maze_{seed}_symbols','text':wire,'truncated':False})
    if row['status']=='ok' and row['code']!=patched:
        raise RuntimeError('Official patch materialization changed expected bytes')
    return row,wire


def main():
    import reasoning_gym

    started=monotonic()
    cfg,_,_=inputs()
    check=subprocess.run([sys.executable,str(UP/'scripts/checks/verify_grader_tree.py'),
        '--rg-root',str(PREVIOUS/'vendor/reasoning-gym')],capture_output=True,text=True,timeout=30)
    with (HERE/'OFFICIAL_GRADER_CHECK.log').open('x',encoding='utf-8') as out:
        out.write(check.stdout+check.stderr)
    if check.returncode or cfg['grader_sha16'] not in check.stdout:
        raise RuntimeError('Pinned grader verification failed')
    verified_artifact(MOVE,['SEALED_BEFORE_SCORING.json','SUMMARY.json'])
    parents=read(MOVE/'SEALED_BEFORE_SCORING.json')
    if [p['proposer_seed'] for p in parents]!=[4301,4302] or any(p['status']!='ok' for p in parents):
        raise RuntimeError('Parent candidates differ from the diagnosed pair')
    rows=[]
    for p in parents:
        seed=p['proposer_seed']
        original=p['code']
        expected=change_symbols(original,seed)
        row,wire=realize(original,expected,seed)
        for label,value in [('parent.py.txt',original),('edited.py.txt',expected),('protocol.txt',wire)]:
            with (HERE/f'{seed}_{label}').open('xb') as f:
                f.write(value.encode('utf-8'))
        with (HERE/f'{seed}_symbols.diff').open('x',encoding='utf-8',newline='\n') as f:
            f.writelines(unified_diff(original.splitlines(keepends=True),expected.splitlines(keepends=True),
                           fromfile=f'{seed}/parent.py',tofile=f'{seed}/symbols.py'))
        row.update(proposer_seed=seed,parent_code_sha256=hash_bytes(original.encode('utf-8')),
                   intended_code_sha256=hash_bytes(expected.encode('utf-8')))
        rows.append(row)
        print(seed,'application',row['status'],row['parse_errors'],flush=True)
    dump(HERE/'SEALED_BEFORE_SCORING.json',rows)
    traces=HERE/'cpu_trace'
    traces.mkdir()
    worker=traces/'worker.py'
    worker.write_text(worker_source(),encoding='utf-8')
    data=read(BOOT/'FEW_DATA.json')['maze']['score']
    seed_rows=read(BOOT/'few/RESULTS.json')['seed']['maze']['rows']
    ds=reasoning_gym.create_dataset('maze',seed=data['seed'],size=len(seed_rows))
    rescues=set()
    for row in rows:
        row['tasks']=[]
        if row['status']!='ok' or row['explicit_noop']:
            continue
        for old,e,s in zip(seed_rows,data['entries'],data['solver_seeds'],strict=True):
            baseline,cached=cache_for(old)
            if old['solver_seed']!=s or baseline['public_input']['question']!=e['question']:
                raise RuntimeError('Original question/seed mismatch')
            eng=OfflineCache(old['task_key'],cached)
            key=f'{row["key"]}_{old["item"]}'
            raw=HERE/'tasks'/(key+'.json')
            try:
                verdict=execute(row['code'],e['question'],eng,s,HERE/'tasks',key)
            except MissingCache:
                result={'status':'unmeasured_cache_miss','score':None,'answer':None}
                replay=replay_prefix(worker,row['code'],read(raw),traces,key)
            else:
                result=grade(ds,e,verdict)
                replay=trace_task(worker,row['code'],raw,traces)
                if replay['status']!='MATCH':
                    raise RuntimeError('Scored task trace did not match original execution')
            dump(traces/(key+'.json'),replay)
            obs=observed_bfs(row['code'],replay,result['score'] is not None)
            pop_lines={i for i,line in enumerate(row['code'].splitlines(),1)
                       if 'queue.pop(0)' in line or 'queue.popleft()' in line}
            searched=bool(pop_lines.intersection(obs['bfs_lines']))
            row['tasks'].append({'task_id':old['task_key'],'solver_seed':s,'seed_score':old['score'],
                **result,**obs,'actual_queue_pop':searched,'cache_hits':eng.hits,'cache_misses':eng.misses,
                'trace_status':replay['status']})
            if old['score']<1 and result['score']==1:
                rescues.add(old['task_key'])
            print(key,'entered',obs['bfs_entered'],'searched',searched,'score',result['score'],flush=True)
        row['scored']=sum(t['score'] is not None for t in row['tasks'])
        row['correct']=sum(t['score']==1 for t in row['tasks'])
    dump(HERE/'SUMMARY.json',{'intervention':'human symbols only; literal replacement preserves comparison operators',
        'slots':rows,'parent_sha256':sha(MOVE/'SEALED_BEFORE_SCORING.json'),
        'seed_scores':{x['task_key']:x['score'] for x in seed_rows},
        'applied':sum(r['status']=='ok' and not r['explicit_noop'] for r in rows),
        'bfs_entered_candidates':sum(any(t['bfs_entered'] for t in r['tasks']) for r in rows),
        'actual_search_candidates':sum(any(t['actual_queue_pop'] for t in r['tasks']) for r in rows),
        'rescued_ids':sorted(rescues),'new_model_requests':0,'updates':0,
        'grader':cfg['grader_sha16']})
    dump(HERE/'EXIT.json',{'exit_code':0,'elapsed_seconds':monotonic()-started,
        'model_process_exited':True,'mode':'offline_cpu'})


if __name__=='__main__':
    main()
