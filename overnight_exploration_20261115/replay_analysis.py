"""Replay saved-output analysis and tiny CPU mathematics into an exclusive new folder."""
import argparse
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import shutil
import sys
import zipfile

B=Path(__file__).resolve().parent


def read(p):return json.loads(p.read_text())
def sha(raw):return hashlib.sha256(raw).hexdigest()
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
def equivalent(a,b):
    if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,list):return isinstance(b,list) and len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool):return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10)
    return a==b
def compare(original,replayed,ignored):
    a,b=read(original),read(replayed)
    for k in ignored:a.pop(k,None);b.pop(k,None)
    if not equivalent(a,b):raise AssertionError('Replay differs: '+str(replayed))


def main(out):
    out=out.resolve();out.mkdir(exist_ok=False)
    if any(x in sys.modules for x in ('torch','transformers','peft','bitsandbytes')):raise RuntimeError('Use a clean stdlib-only process')
    manifest=read(B/'publication/ARCHIVE.json');pieces=[]
    for row in manifest['parts']:
        value=(B/'publication'/row['path']).read_bytes()
        assert len(value)==row['bytes'] and sha(value)==row['sha256'];pieces.append(value)
    archive=b''.join(pieces)
    assert len(archive)==manifest['archive_bytes'] and sha(archive)==manifest['archive_sha256']
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert z.testzip() is None
        for row in manifest['members']:
            dest=(out/row['path']).resolve()
            if not dest.is_relative_to(out):raise RuntimeError('Archive path outside exclusive replay folder')
            raw=z.read(row['path']);assert sha(raw)==row['sha256']
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as f:f.write(raw)
    probe=B/'new_question_interaction_v1';copy=out/'new_question_interaction_v1'
    for name in ('EXECUTION_SCOPE.json','IMPLEMENTATION.json','PLAN.md','DATA.json','GOLD.json','REAL_EXIT.json'):
        shutil.copyfile(probe/name,copy/name)
    # The unchanged producer verifies its original pinned source tree. This does not bypass its source gate.
    sys.path.insert(0,str(probe))
    real=module(probe/'analyze_real.py','night_replay_real');real.B=copy;real.main()
    compare(probe/'ANALYSIS.json',copy/'ANALYSIS.json',('analysis_seconds',))
    math_dir=out/'math_replay';math_dir.mkdir()
    exact=module(B/'coma_assumptions_cpu.py','night_replay_math');exact.B=math_dir;exact.main()
    compare(B/'coma_assumptions/RESULTS.json',math_dir/'coma_assumptions/RESULTS.json',('CPU_seconds','peak_RSS_KiB'))
    selector_dir=out/'selection_replay';(selector_dir/'new_question_interaction_v1').mkdir(parents=True)
    shutil.copyfile(probe/'ANALYSIS.json',selector_dir/'new_question_interaction_v1/ANALYSIS.json')
    selection=module(B/'support_selection_cpu.py','night_replay_selection');selection.B=selector_dir;selection.main()
    compare(B/'SUPPORT_SELECTION_RESULTS.json',selector_dir/'SUPPORT_SELECTION_RESULTS.json',('elapsed_seconds',))
    assert not any(x in sys.modules for x in ('torch','transformers','peft','bitsandbytes'))
    result={'status':'PASS_READ_ONLY_ANALYSIS_REPLAY','real_saved_trace_results_match':True,'exact_CPU_math_matches':True,
            'support_selection_sensitivity_matches':True,'archive_members_verified':len(manifest['members']),
            'new_model_loads':0,'new_model_requests':0,'GPU_operations':0,'parameter_updates':0,
            'ignored_only_elapsed_and_peak_RSS_fields':True}
    with (out/'REPLAY_RESULT.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);main(p.parse_args().out)
