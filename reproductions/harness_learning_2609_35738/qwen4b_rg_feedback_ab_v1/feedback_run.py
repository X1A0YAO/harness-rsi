"""Generate only B, under the original frozen Proposer sampler and fixed corrected Solver."""
import argparse
import ast
import difflib
import json
import re
import subprocess
import sys
import time
import traceback
from decimal import Decimal
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
FIXED = HERE.parent / 'qwen4b_rg_solver_contract_v2'
sys.path.insert(0, str(FIXED))
from recheck import (FAMILIES, GPU, OLD, ROOT, UP, PREVIOUS, configure, frozen, sampling_for, split_summary)
from run import candidate, prompt
from common import append, digest, dump, read, sha
from trial import execute, grade

DIAGNOSIS = 'The answer tags were parsed successfully, but the numeric answer was incorrect.'
INSERTION = '\n\n' + DIAGNOSIS
EVIDENCE_END = '\n</evidence_report>'
A_EXEC = FIXED / 'execution'


def verified_artifact(directory, relative_paths):
    members = read(directory/'publication/EVIDENCE_MANIFEST.json')['members']
    for path in relative_paths:
        if sha(directory/path) != members[path]['sha256']:
            raise RuntimeError('Archived input differs: ' + str(directory/path))


def verified_inputs():
    cfg, data, candidates, parent = frozen()
    gate = read(FIXED/'CPU_GATE.json')
    for path, expected in gate['inputs_sha256'].items():
        if sha(ROOT/path) != expected:
            raise RuntimeError('Corrected Solver workspace file differs: ' + path)
    if gate['status'] != 'PASS' or gate['caps'] != dict(cfg['caps'], proposer_requests=0):
        raise RuntimeError('Corrected Solver gate/config mismatch')
    paths = ['execution/RESULTS.json','execution/MODEL_IDENTITY.json','execution/SOLVER_REQUESTS.jsonl',
             'execution/ADMISSION.json','CPU_GATE.json','EXIT.json','SUMMARY.json']
    paths.extend(str(p.relative_to(FIXED)) for p in sorted((A_EXEC/'tasks').glob('*.json')))
    paths.extend(str(p.relative_to(FIXED)) for p in sorted(A_EXEC.glob('solver_*_generation.json')))
    verified_artifact(FIXED, paths)
    verified_artifact(OLD, ['execution/MODEL_IDENTITY.json','execution/ADMISSION.json'])
    fixed_identity = read(A_EXEC/'MODEL_IDENTITY.json')
    if (fixed_identity != read(OLD/'execution/MODEL_IDENTITY.json') or
            fixed_identity['model_manifest'] != cfg['deployment'] or
            read(FIXED/'EXIT.json')['exit_code'] != 0):
        raise RuntimeError('Corrected Solver identity differs from original Proposer')
    baseline = read(A_EXEC/'RESULTS.json')['families']
    for family in FAMILIES:
        for old, scored in zip(candidates[family], baseline[family]['candidates'], strict=True):
            if any(old[k] != scored[k] for k in old):
                raise RuntimeError('Corrected Solver did not evaluate the frozen candidate')
        # Recompute published slot scoring with both failure policies from the fixed trial outcomes.
        for split in ('dev','heldout'):
            bucket = baseline[family]
            if split_summary(bucket['seed_'+split], bucket['candidates'], split) != bucket['metrics'][split]:
                raise RuntimeError('Baseline slot score mismatch')
    return cfg, data, parent, baseline, fixed_identity


def treat(a):
    if len(a) != 2 or a[1]['content'].count(EVIDENCE_END) != 1 or DIAGNOSIS in a[1]['content']:
        raise RuntimeError('Exact one-sentence insertion unavailable')
    user = a[1]['content'].replace(EVIDENCE_END, INSERTION + EVIDENCE_END, 1)
    b = [a[0].copy(), dict(a[1], content=user)]
    if b[1]['content'].replace(INSERTION + EVIDENCE_END, EVIDENCE_END, 1) != a[1]['content']:
        raise RuntimeError('Uncontrolled prompt edit')
    return b


def diagnosis_check(family, data, base):
    import reasoning_gym
    from reasoning_gym.utils import extract_answer
    block = data[family]['dev']
    ds = reasoning_gym.create_dataset(family, seed=block['seed'], size=len(block['entries']))
    checks = []
    for entry, row, seed in zip(block['entries'], base['rows'], block['solver_seeds'], strict=True):
        task = read(A_EXEC/'tasks'/(row['task_key']+'.json'))
        rpc = [e for e in task['events'] if e['kind']=='solver']
        if grade(ds, entry, task['verdict'])['score'] != 0. or len(rpc) != 1:
            raise RuntimeError('Dev diagnosis does not match original grader')
        text = rpc[0]['solver_response']
        parsed = extract_answer(text)
        actual = Decimal(parsed) if parsed is not None and re.fullmatch(r'[+-]?\d+', parsed) else None
        expected = Decimal(str(entry['answer']))
        if (actual is None or actual == expected or row['status'] != 'ok' or row['score'] != 0.
                or not row['tagged'] or parsed != row['scorer_input'] or row['answer'] != text
                or rpc[0]['reply'] != {'shape':'text','value':text}
                or task['public_input']['question'] != entry['question'] or rpc[0]['seed'] != seed):
            raise RuntimeError('A shown Dev failure does not support the diagnosis: ' + row['task_key'])
        checks.append({'task_key':row['task_key'],'solver_seed':seed,'tags_extracted':True,
                       'valid_numeric_token':True,'numeric_answer_incorrect':True,'official_score':0.})
    return checks


def snapshots(cfg, data, parent, baseline):
    import importlib.metadata
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg['deployment']['tokenizer_path'],
                                               local_files_only=True, trust_remote_code=False)
    checks = {}
    treatments = {}
    for family in FAMILIES:
        checks[family] = diagnosis_check(family, data, baseline[family]['seed_dev'])
        for i, seed in enumerate(cfg['proposer_seeds'][family], 1):
            key = f'{family}_branch_{i}'
            generation = read(OLD/'execution'/(key+'_generation.json'))
            a = prompt(family, parent, baseline[family]['seed_dev'], data[family]['dev']['entries'], i)
            b = treat(a)
            ids = lambda m:tokenizer.apply_chat_template(m, tokenize=True, add_generation_prompt=True,
                                                         enable_thinking=False)
            a_ids, b_ids = ids(a), ids(b)
            if (a != generation['messages'] or a_ids != generation['prompt_ids']
                    or generation['seed'] != seed or generation['role'] != 'proposer'
                    or generation['sampling'] != sampling_for('proposer', {})
                    or len(b_ids) > cfg['caps']['prompt_tokens']):
                raise RuntimeError('A frozen arm cannot be reused: ' + key)
            scored = baseline[family]['candidates'][i-1]
            for split in ('dev','heldout'):
                for result in [baseline[family]['seed_'+split], scored.get(split)]:
                    if result is None:
                        continue
                    for row, solver_seed, item in zip(result['rows'],data[family][split]['solver_seeds'],
                                                       data[family][split]['entries'], strict=True):
                        old = read(A_EXEC/'tasks'/(row['task_key']+'.json'))
                        if (old['public_input']['question']!=item['question'] or row['solver_seed']!=solver_seed or
                            any(e['seed']!=solver_seed+j or e['sampling']!=sampling_for('solver',e['kwargs'])
                                for j,e in enumerate(x for x in old['events'] if x['kind']=='solver'))):
                            raise RuntimeError('A fixed execution not comparable: ' + row['task_key'])
            if any(x['question'] in b[1]['content'] for x in data[family]['heldout']['entries']):
                raise RuntimeError('Independent question appears in Proposer prompt')
            treatments[key] = {'family':family,'branch':i,'seed':seed,'A':a,'B':b,
                'A_sha256':digest(a),'B_sha256':digest(b),'A_input_tokens':len(a_ids),
                'B_input_tokens':len(b_ids),'B_input_ids_sha256':digest(b_ids)}
    deps = read(A_EXEC/'ADMISSION.json')['versions']
    if any(importlib.metadata.version(k) != v for k,v in deps.items()):
        raise RuntimeError('CPU dependency versions differ from fixed model')
    return treatments, checks


def check_codes():
    inputs = [HERE/'PLAN.md', HERE/'feedback_run.py', HERE/'launch.py',
              FIXED/'publication/EVIDENCE_MANIFEST.json', OLD/'publication/EVIDENCE_MANIFEST.json']
    return {str(x.relative_to(ROOT)):sha(x) for x in inputs}


def cpu_stage(cfg,data,parent,baseline):
    check = subprocess.run([sys.executable, str(UP/'scripts/checks/verify_grader_tree.py'),
             '--rg-root', str(PREVIOUS/'vendor/reasoning-gym')], capture_output=True,text=True,timeout=30)
    with (HERE/'OFFICIAL_GRADER_CHECK.log').open('x') as log:
        log.write(check.stdout+check.stderr)
    tree = subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip()
    dirty = subprocess.check_output(['git','-C',str(UP),'-c','core.filemode=false','-c','core.autocrlf=true',
                                     'status','--porcelain','--untracked-files=no'],text=True)
    if check.returncode or cfg['grader_sha16'] not in check.stdout or tree!=cfg['upstream_commit'] or dirty.strip():
        raise RuntimeError('Pinned upstream or grader failed CPU check')
    for source in HERE.glob('*.py'):
        ast.parse(source.read_text(), filename=str(source))
    prompts, checks = snapshots(cfg,data,parent,baseline)
    dump(HERE/'PROMPTS.json', prompts)
    with (HERE/'PROMPTS.diff').open('x',encoding='utf-8',newline='\n') as log:
        for key,d in prompts.items():
            log.writelines(difflib.unified_diff(d['A'][1]['content'].splitlines(keepends=True),
                                             d['B'][1]['content'].splitlines(keepends=True),
                                             fromfile=key+'/A',tofile=key+'/B',n=2))
    dump(HERE/'CPU_GATE.json', {'status':'PASS','prior_interface_and_grade_verified':True,
         'A_original_messages_and_input_ids_equal':len(prompts),'A_reused_candidate_slots':6,
         'diagnosis_checks':checks,'prompts_sha256':sha(HERE/'PROMPTS.json'),
         'prompt_diff_sha256':sha(HERE/'PROMPTS.diff'),'inputs_sha256':check_codes(),'caps':cfg['caps'],
         'new_model_loads':0,'new_model_requests':0,'updates':0})
    print('CPU PASS: diagnosis true on 4/4 dev records; 6/6 original prompt/token/seed matches.',flush=True)


def evaluation(code,family,split,condition,data,engine,out):
    import reasoning_gym
    block = data[family][split]
    ds = reasoning_gym.create_dataset(family,seed=block['seed'],size=len(block['entries']))
    results = []
    for i,(entry,seed) in enumerate(zip(block['entries'],block['solver_seeds'],strict=True)):
        key=f'{family}_{split}_{condition}_{i}'
        try:
            verdict=execute(code,entry['question'],engine,seed,out/'tasks',key)
        except ValueError as exc:
            if not str(exc).startswith('Unsupported local Solver request fields:'):
                raise
            # The identical fixed transport refused the capability before any unsupported model call.
            trace=read(out/'tasks'/(key+'.json'))
            verdict={'status':'unsupported_solver_request','error':str(exc),
                     'calls':sum('generation_key' in event for event in trace['events'])}
        row=grade(ds,entry,verdict)
        row.update(item=i,task_key=key,solver_seed=seed)
        append(out/'SCORES.jsonl',row)
        results.append(row)
    return {'rows':results,'mean':mean(r['score'] for r in results),
            'perfect':sum(r['score']==1 for r in results),'runtime_ok':all(r['status']=='ok' for r in results)}


def gpu_stage(cfg,data,parent,baseline,identity):
    gate=read(HERE/'CPU_GATE.json')
    if (gate['status']!='PASS' or gate['caps']!=cfg['caps'] or gate['inputs_sha256']!=check_codes()
            or gate['prompts_sha256']!=sha(HERE/'PROMPTS.json') or gate['prompt_diff_sha256']!=sha(HERE/'PROMPTS.diff')):
        raise RuntimeError('GPU refused stale CPU gate')
    out=HERE/'execution'
    out.mkdir()
    engine=None
    started=time.monotonic()
    try:
        engine=GPU(out,cfg)
        if read(out/'MODEL_IDENTITY.json')!=identity:
            raise RuntimeError('Live model/hash differs from A')
        rows={family:[] for family in FAMILIES}
        for k,d in read(HERE/'PROMPTS.json').items():
            family=d['family']
            key='B_'+k
            g=engine.generate(d['B'],'proposer',d['seed'],key,sampling_for('proposer',{}))
            if digest(g['prompt_ids'])!=d['B_input_ids_sha256']:
                raise RuntimeError('Live tokenizer output differs from checked B')
            row=candidate(family,parent,g)
            row.update(branch=d['branch'],proposer_seed=d['seed'],completion_tokens=len(g['completion_ids']))
            dump(out/(key+'_candidate.json'),row)
            rows[family].append(row)
            print(f'{key} {row["status"]}; {row["completion_tokens"]} tokens; truncation={row["truncated"]}',flush=True)
        dump(out/'SEALED_BEFORE_SCORING.json',rows)
        results={}
        for split in ('dev','heldout'):
            for family,branches in rows.items():
                for row in branches:
                    if row['status']=='ok' and not row['explicit_noop']:
                        row[split]=evaluation(row['code'],family,split,row['key'],data,engine,out)
                        print(f'{row["key"]} {split}: {row[split]["mean"]:.3f}',flush=True)
        for family, branches in rows.items():
            results[family]={'candidates':branches,'metrics':{s:split_summary(
                baseline[family]['seed_'+s],branches,s) for s in ('dev','heldout')}}
        dump(out/'RESULTS.json',{'status':'COMPLETE','B':results,'telemetry':engine.final(),
                                 'worker_elapsed_s':time.monotonic()-started})
    except Exception:
        dump(out/'FAILURE.json',{'traceback':traceback.format_exc(),
             'counts':engine.count if engine is not None else None})
        raise


def main():
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--cpu',action='store_true')
    group.add_argument('--gpu',action='store_true')
    args=p.parse_args()
    configure()
    cfg,data,parent,baseline,identity=verified_inputs()
    cfg['caps'].update(task_executions=24,solver_requests=48,new_tokens=18432)
    if args.cpu:
        cpu_stage(cfg,data,parent,baseline)
    else:
        gpu_stage(cfg,data,parent,baseline,identity)


if __name__=='__main__':
    main()
