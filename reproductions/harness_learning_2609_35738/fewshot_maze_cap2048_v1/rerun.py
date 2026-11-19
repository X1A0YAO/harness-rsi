"""Repeat exactly two archived maze generations with only the output cap changed."""
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
BOOT=HERE.parent/'proposer_bootstrap_v1'
sys.path.insert(0,str(BOOT))
from experiment_bootstrap import configure,history,verified_artifact,evaluation,GPU,UP,PREVIOUS
from common import read,dump,sha,digest
from run import candidate

SLOTS=('few_shot_maze_1','few_shot_maze_2')
CAPS={'model_loads':1,'proposer_requests':2,'solver_requests':8,'task_executions':4,
      'new_tokens':6144,'wall_seconds':1500,'updates':0,'backwards':0,'external_api_calls':0}


def inputs():
    configure()
    cfg,_,parent,_,_,identity=history.inputs()
    archived=['FROZEN.json','FEW_DATA.json','few/RESULTS.json','few/MODEL_IDENTITY.json',
              'FEW_EXIT.json']
    archived.extend(f'few/{slot}_{kind}.json' for slot in SLOTS for kind in ('generation','candidate'))
    verified_artifact(BOOT,archived)
    if read(BOOT/'FEW_EXIT.json')['exit_code']!=0 or read(BOOT/'few/MODEL_IDENTITY.json')!=identity:
        raise RuntimeError('Archived few-shot run differs')
    cfg['caps'].update(CAPS)
    return cfg,parent,identity


def prepare(cfg,parent):
    result=subprocess.run([sys.executable,str(UP/'scripts/checks/verify_grader_tree.py'),
        '--rg-root',str(PREVIOUS/'vendor/reasoning-gym')],capture_output=True,text=True,timeout=30)
    with (HERE/'OFFICIAL_GRADER_CHECK.log').open('x') as log:
        log.write(result.stdout+result.stderr)
    if result.returncode or cfg['grader_sha16'] not in result.stdout:
        raise RuntimeError('Official grader identity failed')
    old_cfg=read(BOOT/'FROZEN.json')
    data=read(BOOT/'FEW_DATA.json')
    frozen=read(BOOT/'few/RESULTS.json')
    base=frozen['seed']['maze']
    for i,b in enumerate(base['rows']):
        e=data['maze']['score']['entries'][i]
        name='few/tasks/'+b['task_key']+'.json'
        verified_artifact(BOOT,[name])
        if (read(BOOT/name)['public_input']['question']!=e['question'] or
            b['solver_seed']!=data['maze']['score']['solver_seeds'][i]):
            raise RuntimeError('Original scoring pairing changed')
    roster=[]
    for i,slot in enumerate(SLOTS,1):
        g=read(BOOT/'few'/(slot+'_generation.json'))
        row=read(BOOT/'few'/(slot+'_candidate.json'))
        if (g['key']!=slot or g['role']!='proposer' or not g['truncated'] or len(g['completion_ids'])!=1024
            or g['sampling']!=cfg['sampling_defaults']['proposer'] or
            g['seed']!=old_cfg['seeds']['few']['maze'][i-1] or row['branch']!=i or
            parent not in g['messages'][1]['content']):
            raise RuntimeError('Unexpected archived sample for '+slot)
        roster.append({'key':slot,'branch':i,'seed':g['seed'],'messages':g['messages'],
            'prompt_ids_sha256':digest(g['prompt_ids']),'original_completion_ids':g['completion_ids'],
            'old_sampling':g['sampling'],'sampling':dict(g['sampling'],max_new_tokens=2048)})
    dump(HERE/'ROSTER.json',roster)
    dump(HERE/'CPU_GATE.json',{'status':'PASS','caps':CAPS,'roster_sha256':sha(HERE/'ROSTER.json'),
        'data_sha256':sha(BOOT/'FEW_DATA.json'),'grader_sha16':cfg['grader_sha16'],
        'sources':{n:sha(HERE/n) for n in ('rerun.py','launch.py')}})
    print('CPU PASS: exact archived prompts, seed, solver pairing and official grader.',flush=True)


def gpu(cfg,parent,identity):
    gate=read(HERE/'CPU_GATE.json')
    if (gate['status']!='PASS' or gate['caps']!=CAPS or gate['roster_sha256']!=sha(HERE/'ROSTER.json')
        or gate['data_sha256']!=sha(BOOT/'FEW_DATA.json')
        or any(sha(HERE/n)!=value for n,value in gate['sources'].items())):
        raise RuntimeError('Stale CPU gate')
    out=HERE/'execution'
    out.mkdir()
    engine=GPU(out,cfg)
    if read(out/'MODEL_IDENTITY.json')!=identity:
        raise RuntimeError('Frozen model identity changed')
    rows=[]
    for slot in read(HERE/'ROSTER.json'):
        key=slot['key']+'_2048'
        g=engine.generate(slot['messages'],'proposer',slot['seed'],key,slot['sampling'])
        if digest(g['prompt_ids'])!=slot['prompt_ids_sha256']:
            raise RuntimeError('Live input IDs differ')
        got=g['completion_ids']
        old=slot['original_completion_ids']
        divergence=next((j for j,(x,y) in enumerate(zip(got,old),1) if x!=y),None)
        if divergence is None and len(got)<len(old):
            divergence=len(got)+1
        row=candidate('maze',parent,g)
        row.update(branch=slot['branch'],proposer_seed=slot['seed'],new_tokens=len(got),
            prefix_1024_equal=divergence is None,first_divergence_1_based=divergence,
            stop='eos' if got[-1] in engine.eos else 'length',last_token=got[-1],
            bfs_text=bool(re.search(r'\bbfs\b|breadth.first',g['text'],re.I)),
            manifest_marker_present='===CHANGE_MANIFEST===' in g['text'])
        rows.append(row)
        dump(out/(key+'_candidate.json'),row)
        print(key,len(got),row['stop'],'prefix_match',row['prefix_1024_equal'],row['status'],flush=True)
    dump(out/'SEALED_BEFORE_SCORING.json',rows)
    data=read(BOOT/'FEW_DATA.json')
    seed=read(BOOT/'few/RESULTS.json')['seed']['maze']
    for row in rows:
        if row['status']=='ok' and not row['explicit_noop']:
            row['score']=evaluation(row['code'],'maze','score',row['key'],data,engine,out)
            print(row['key'],'scores',[r['score'] for r in row['score']['rows']],flush=True)
    dump(out/'RESULTS.json',{'slots':rows,'seed':seed,'telemetry':engine.final()})


if __name__=='__main__':
    cfg,parent,identity=inputs()
    {'cpu':lambda:prepare(cfg,parent),'gpu':lambda:gpu(cfg,parent,identity)}[sys.argv[1]]()
