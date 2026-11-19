"""Move only the manifest and evaluate exact archived maze tasks without model requests."""
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from time import monotonic

HERE=Path(__file__).resolve().parent
CAP=HERE.parent/'fewshot_maze_cap2048_v1'
sys.path.insert(0,str(CAP))
from rerun import BOOT,UP,PREVIOUS,inputs,verified_artifact,candidate
from common import dump,read,sha
from trial import execute,grade
from audit_paths import worker_source,trace_task
from task_executor import sandbox_command
from local_model import sampling_for

SLOTS=('few_shot_maze_1_2048','few_shot_maze_2_2048')
MARK=b'===CHANGE_MANIFEST===\n'
COMPONENTS=re.compile(rb'^<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE(?=\n|$)',re.S|re.M)


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def move_manifest(original):
    if not original.startswith(MARK) or original.count(MARK)!=1:
        raise RuntimeError('Expected one leading manifest')
    manifest,separator,patch_tail=original.partition(b'\n<<<<<<< SEARCH\n')
    if not separator:
        raise RuntimeError('Expected the archived manifest/patch boundary')
    patch=b'<<<<<<< SEARCH\n'+patch_tail
    json.loads(manifest[len(MARK):])
    moved=patch+b'\n'+manifest
    tail=moved[len(patch)+1:]
    if tail+b'\n'+moved[:len(patch)]!=original:
        raise RuntimeError('Byte permutation is not reversible')
    old_blocks=COMPONENTS.findall(patch)
    new_blocks=COMPONENTS.findall(moved)
    if not old_blocks or old_blocks!=new_blocks:
        raise RuntimeError('SEARCH/REPLACE bytes changed')
    return moved,{'original_sha256':hash_bytes(original),'moved_sha256':hash_bytes(moved),
        'manifest_sha256':hash_bytes(manifest),'json_sha256':hash_bytes(manifest[len(MARK):]),
        'patch_sha256':hash_bytes(patch),'patch_bytes':len(patch),
        'full_reply_bytes':len(original),'inverse_reconstructed_exact_bytes':True,
        'blocks':[{'search_sha256':hash_bytes(s),'replace_sha256':hash_bytes(r)} for s,r in old_blocks]}


class MissingCache(Exception):
    pass


class OfflineCache:
    def __init__(self, task, cached):
        self.id=task
        self.cached=cached
        self.hits=0
        self.misses=[]

    def guard(self):
        pass

    def task(self,key):
        pass

    def completion(self,messages,kwargs,seed,key):
        for event,generation in self.cached:
            if (event['messages']==messages and event['kwargs']==kwargs and event['seed']==seed and
                generation['sampling']==sampling_for('solver',kwargs)):
                self.hits+=1
                return generation
        self.misses.append({'seed':seed,'messages':messages,'kwargs':kwargs,
            'comparisons':[{'same_messages':e['messages']==messages,'same_kwargs':e['kwargs']==kwargs,
                            'same_seed':e['seed']==seed} for e,_ in self.cached]})
        raise MissingCache('No matching recorded Solver request for '+self.id)


def cache_for(base):
    key=base['task_key']
    name='few/tasks/'+key+'.json'
    verified_artifact(BOOT,[name])
    old=read(BOOT/name)
    cached=[]
    for event in old['events']:
        if event['kind']!='solver':
            continue
        path='few/'+event['generation_key']+'_generation.json'
        verified_artifact(BOOT,[path])
        g=read(BOOT/path)
        if (g['role']!='solver' or g['messages']!=event['messages'] or g['seed']!=event['seed']
                or g['text']!=event['solver_response']):
            raise RuntimeError('Cached request and generation differ')
        cached.append((event,g))
    return old,cached


def replay_prefix(worker,code,raw,out,key):
    """On cache miss, observe the real prefix up to the unanswered RPC without grading."""
    requests=[e for e in raw['events'] if e['kind']=='solver']
    payload={'code':code,'question':raw['public_input']['question'],'timeout_s':120}
    stdin=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in
                  [payload,*[e['reply'] for e in requests if 'reply' in e]])
    env=dict(PATH='/usr/bin',LANG='C.UTF-8',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',PYTHONHASHSEED='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             PYTHONDONTWRITEBYTECODE='1')
    cmd=sandbox_command(env)
    cmd[cmd.index('/task/harness_child.py')-1]=str(worker)
    with (out/(key+'.stderr')).open('x') as stderr:
        p=subprocess.run(cmd,input=stdin,text=True,encoding='utf-8',stdout=subprocess.PIPE,
                         stderr=stderr,timeout=125)
    events=[json.loads(s[5:]) for s in p.stdout.splitlines() if s.startswith('@RPC@')]
    rpc=lambda batch:[(e['messages'],e['kwargs']) for e in batch if e['kind']=='solver']
    trace=[e for e in events if e['kind']=='executed_lines']
    if p.returncode or len(trace)!=1 or rpc(events)!=rpc(requests):
        raise RuntimeError('Unanswered RPC trace did not reproduce primary execution')
    return {'status':'MATCH_TO_UNANSWERED_RPC','executed_lines':trace[0]['lines'],'events':events}


def observed_bfs(code,trace,scored):
    executed=set(map(int,trace.get('executed_lines',{})))
    functions={n.name:n for n in ast.parse(code).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    hits=lambda name: sorted(x for x in executed if functions[name].lineno<x<=functions[name].end_lineno)
    bfs=hits('_bfs')
    parse=hits('_parse_grid')
    loops=[x.lineno for x in ast.walk(functions['_bfs']) if isinstance(x,ast.While)]
    result=next((e.get('result',{}) for e in trace['events'] if e['kind']=='result'),{})
    details=result.get('traces',{})
    contributed=bool(scored and any(x in executed for x in loops) and details.get('method')=='bfs_compute'
                     and result.get('answer')==f'<answer>{details.get("steps")}</answer>')
    return {'parse_grid_lines':parse,'bfs_lines':bfs,'bfs_entered':bool(bfs),
            'queue_loop_executed':any(x in executed for x in loops),'contributed_to_answer':contributed}


def main():
    import reasoning_gym
    start=monotonic()
    cfg,parent,_=inputs()
    check=subprocess.run([sys.executable,str(UP/'scripts/checks/verify_grader_tree.py'),
        '--rg-root',str(PREVIOUS/'vendor/reasoning-gym')],capture_output=True,text=True,timeout=30)
    (HERE/'OFFICIAL_GRADER_CHECK.log').write_text(check.stdout+check.stderr,encoding='utf-8')
    if check.returncode or cfg['grader_sha16'] not in check.stdout:
        raise RuntimeError('Pinned grader verification failed')
    names=['SUMMARY.json','execution/RESULTS.json']
    names.extend(f'execution/{key}_{kind}.json' for key in SLOTS for kind in ('generation','candidate'))
    verified_artifact(CAP,names)
    rows=[]
    for key in SLOTS:
        old=read(CAP/'execution'/(key+'_generation.json'))
        raw=old['text'].encode('utf-8')
        moved,hashes=move_manifest(raw)
        for label,value in [('original',raw),('moved',moved)]:
            with (HERE/(key+'_'+label+'.txt')).open('xb') as dest:
                dest.write(value)
        g=dict(old,text=moved.decode('utf-8'),key=key+'_moved')
        item=candidate('maze',parent,g)
        item.update(proposer_seed=old['seed'],hashes=hashes,
            original_status=read(CAP/'execution'/(key+'_candidate.json'))['status'])
        rows.append(item)
        print(key,'applied',item['status'],flush=True)
    dump(HERE/'SEALED_BEFORE_SCORING.json',rows)
    replay=HERE/'cpu_replay'
    replay.mkdir()
    worker=replay/'worker.py'
    worker.write_text(worker_source(),encoding='utf-8')
    block=read(BOOT/'FEW_DATA.json')['maze']['score']
    base=read(BOOT/'few/RESULTS.json')['seed']['maze']['rows']
    ds=reasoning_gym.create_dataset('maze',seed=block['seed'],size=len(base))
    rescues=set()
    for item in rows:
        item['tasks']=[]
        if item['status']!='ok' or item['explicit_noop']:
            continue
        for old,entry,solver_seed in zip(base,block['entries'],block['solver_seeds'],strict=True):
            ref,replies=cache_for(old)
            if ref['public_input']['question']!=entry['question'] or old['solver_seed']!=solver_seed:
                raise RuntimeError('Question or Solver seed differs')
            eng=OfflineCache(old['task_key'],replies)
            key=f'{item["key"]}_{old["item"]}'
            tasks=HERE/'tasks'
            raw=tasks/(key+'.json')
            try:
                verdict=execute(item['code'],entry['question'],eng,solver_seed,tasks,key)
            except MissingCache:
                result={'status':'unmeasured_cache_miss','score':None,'answer':None}
                evidence=replay_prefix(worker,item['code'],read(raw),replay,key)
            else:
                result=grade(ds,entry,verdict)
                evidence=trace_task(worker,item['code'],raw,replay)
                if evidence['status']!='MATCH':
                    raise RuntimeError('CPU trace did not reproduce scored trial')
            dump(replay/(key+'.json'),evidence)
            item['tasks'].append({'task_id':old['task_key'],'solver_seed':solver_seed,
              'seed_score':old['score'],**result,**observed_bfs(item['code'],evidence,result['score'] is not None),
              'cache_hits':eng.hits,'cache_misses':eng.misses,'trace_status':evidence['status']})
            print(item['key'],old['task_key'],result['status'],result['score'],flush=True)
            if old['score']<1 and result['score']==1:
                rescues.add(old['task_key'])
        item['scored']=sum(x['score'] is not None for x in item['tasks'])
        item['full_credit']=sum(x['score']==1 for x in item['tasks'])
    unresolved={t['task_id'] for r in rows for t in r['tasks'] if t['score'] is None}
    dump(HERE/'SUMMARY.json',{'slots':rows,'official_grader_sha16':cfg['grader_sha16'],
      'cap_summary_sha256':sha(CAP/'SUMMARY.json'),'original_applied':0,
      'seed_scores':{x['task_key']:x['score'] for x in base},
      'applied':sum(x['status']=='ok' and not x['explicit_noop'] for x in rows),
      'attempted_trials':sum(len(r['tasks']) for r in rows),
      'distinct_confirmed_rescues':sorted(rescues),'independent_ids_with_unmeasured_paths':sorted(unresolved),
      'model_loads':0,'new_solver_requests':0,'generated_tokens':0,'updates':0})
    dump(HERE/'EXIT.json',{'exit_code':0,'elapsed_seconds':monotonic()-start,'model_process_exited':True,
      'mode':'offline_cpu'})


if __name__=='__main__':
    main()
