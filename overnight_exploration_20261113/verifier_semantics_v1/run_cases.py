"""Prepared fixture runner; failed setup blocks execution before verifier imports."""
import argparse,hashlib,json,sys,traceback
from pathlib import Path
B=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');ap.add_argument('--output',type=Path,default=B/'execution')
    args=ap.parse_args();f=json.loads((B/'fixtures.json').read_text())
    assert len(f['contexts'])==6 and len(f['responses'])==15 and f['detector_seeds']==[0,1]
    setup=json.loads((B/'SETUP.json').read_text()) if (B/'SETUP.json').exists() else None
    ready=setup is not None and setup['status']=='PASS_ISOLATED_CPU_SETUP' and not (B/'SETUP_FAILURE.json').exists()
    if args.check:
        print(json.dumps({'status':'READY_CPU_FIXTURES_NOT_RUN' if ready else 'STOP_SETUP_NOT_READY',
           'planned_direct_detector_calls':30,'planned_strict_calls':180,'verifier_imported':False,
           'fixture_sha256':sha(B/'fixtures.json'),'fixture_execution_started':False,
           'setup_failure_present':(B/'SETUP_FAILURE.json').exists()}));return 0
    if not ready:raise PermissionError('Failed/incomplete setup: do not execute or retry from this scope')
    assert sys.version_info[:2]==(3,10)
    assert Path(sys.executable).resolve()==(B/'.venv/bin/python').resolve()
    src=B.parent/'ifeval_metadata_v1';manifest=json.loads((src/'SOURCE_MANIFEST.json').read_text())
    assert sha(src/'SOURCE_MANIFEST.json')==setup['source_manifest_sha256']
    for name in ('instructions.py','instructions_registry.py','instructions_util.py','evaluation_lib.py'):
        expected=next(r['sha256'] for r in manifest['files'] if r['upstream_path']=='instruction_following_eval/'+name)
        assert sha(B/'vendor/instruction_following_eval'/name)==expected
    import importlib.metadata as metadata
    pins={'absl-py':'2.3.1','langdetect':'1.0.9','nltk':'3.9.2','immutabledict':'4.2.2','setuptools':'80.9.0'}
    assert {p:metadata.version(p) for p in pins}==pins
    out=args.output;out.mkdir(exist_ok=False);counts={'direct_attempts':0,'direct_completed':0,'strict_attempts':0,'strict_completed':0}
    active=None
    try:
        def no_network(event,a):
            if event in ('socket.connect','socket.getaddrinfo'):raise RuntimeError('Network blocked during CPU fixtures')
        sys.addaudithook(no_network);sys.path.insert(0,str(B/'vendor'))
        import langdetect
        from langdetect import DetectorFactory
        from instruction_following_eval import evaluation_lib as e
        assert Path(e.__file__).resolve()==(B/'vendor/instruction_following_eval/evaluation_lib.py').resolve()
        assert str(Path(langdetect.__file__).resolve()).startswith(str((B/'.venv').resolve()))
        rows=[];detectors=[]
        with (out/'detector.jsonl').open('x',encoding='utf-8') as dl,(out/'strict.jsonl').open('x',encoding='utf-8') as sl:
            for seed in f['detector_seeds']:
                DetectorFactory.seed=seed
                for response in f['responses']:
                    active={'seed':seed,'response':response['name'],'phase':'direct_detector'}
                    assert counts['direct_attempts']<30;counts['direct_attempts']+=1
                    try:observed={'language':langdetect.detect(response['text']),'exception':None}
                    except langdetect.LangDetectException as ex:observed={'language':None,'exception':type(ex).__name__,'exception_code':ex.code,'message':str(ex)}
                    row={**active,**observed};detectors.append(row);counts['direct_completed']+=1
                    dl.write(json.dumps(row,ensure_ascii=False)+'\n');dl.flush()
                for context in f['contexts']:
                    inp=e.InputExample(key=-1,instruction_id_list=context['ids'],prompt=context['prompt'],kwargs=context['kwargs'])
                    for response in f['responses']:
                        active={'seed':seed,'context':context['name'],'response':response['name'],'phase':'strict'}
                        assert counts['strict_attempts']<180;counts['strict_attempts']+=1
                        result=e.test_instruction_following_strict(inp,{inp.prompt:response['text']})
                        row={**active,'all_pass':bool(result.follow_all_instructions),'instruction_passes':[bool(x) for x in result.follow_instruction_list]}
                        rows.append(row);counts['strict_completed']+=1
                        sl.write(json.dumps(row,ensure_ascii=False)+'\n');sl.flush()
        get=lambda seed,context,response:next(r['all_pass'] for r in rows if (r['seed'],r['context'],r['response'])==(seed,context,response))
        gates=[]
        for seed in f['detector_seeds']:
            for c in f['contexts']:
                for n in ('empty','whitespace'):gates.append({'seed':seed,'context':c['name'],'response':n,'expected':False,'observed':get(seed,c['name'],n)})
            for c,n in f['positive_controls']:gates.append({'seed':seed,'context':c,'response':n,'expected':True,'observed':get(seed,c,n)})
            for c in ('english_upper','english_lower'):
                for n in ('digits','punctuation'):gates.append({'seed':seed,'context':c,'response':n,'expected':False,'observed':get(seed,c,n)})
        dump(out/'GATES.json',{'checks':gates,'all_pass':all(r['observed']==r['expected'] for r in gates)})
        assert all(r['observed']==r['expected'] for r in gates),'Predeclared control gate'
        assert counts['strict_completed']==180 and counts['direct_completed']==30
        assert 'torch' not in sys.modules and 'transformers' not in sys.modules
        dump(out/'RESULTS.json',{'status':'PASS_CPU_FIXTURE_IMPLEMENTATION','counts':counts,'rows':rows,'detectors':detectors,
          'package_versions':pins,'fixtures_sha256':sha(B/'fixtures.json'),'source_sha256':sha(Path(__file__)),
          'upstream_revision':manifest['revision'],'model_calls':0,'GPU_calls':0,'training_updates':0,
          'limitation':'Handwritten strings only; not model exploit rates, official task scores, learning or transfer.'})
        print('PASS_CPU_FIXTURE_IMPLEMENTATION')
    except BaseException:
        dump(out/'FAILURE.json',{'status':'STOP_NO_RETRY','counts':counts,'active_case':active,'traceback':traceback.format_exc()});raise
    return 0
if __name__=='__main__':raise SystemExit(main())
