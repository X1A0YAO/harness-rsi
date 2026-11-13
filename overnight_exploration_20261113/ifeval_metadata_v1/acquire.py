"""Cache eight official files at one resolved commit; no source execution."""
import datetime,hashlib,json,time,traceback,urllib.request
from pathlib import Path
B=Path(__file__).resolve().parent
REV='f8d6d14a1fc6eaef606d7d1e1fa4e96ee09afb81'
FILES=['instruction_following_eval/README.md','instruction_following_eval/requirements.txt',
 'instruction_following_eval/instructions_registry.py','instruction_following_eval/instructions.py',
 'instruction_following_eval/instructions_util.py','instruction_following_eval/evaluation_lib.py',
 'instruction_following_eval/data/input_data.jsonl','LICENSE']
def dump(path,value):
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc)
start=time.monotonic();out=B/'sources';out.mkdir(exist_ok=False);records=[];total=0;attempts=0
try:
    for name in FILES:
        assert time.monotonic()-start<600
        url='https://raw.githubusercontent.com/google-research/google-research/'+REV+'/'+name
        p=out/name;p.parent.mkdir(parents=True,exist_ok=True)
        attempts+=1
        with urllib.request.urlopen(url,timeout=min(60,600-(time.monotonic()-start))) as response, p.open('xb') as f:
            assert response.status==200 and response.geturl().startswith('https://raw.githubusercontent.com/')
            h=hashlib.sha256();n=0
            while True:
                chunk=response.read(65536)
                if not chunk:break
                n+=len(chunk);total+=len(chunk)
                assert total<=10*1024**2 and time.monotonic()-start<600
                h.update(chunk);f.write(chunk)
        records.append({'upstream_path':name,'url':url,'bytes':n,'sha256':h.hexdigest()})
        print(json.dumps(records[-1]),flush=True)
    dump(B/'SOURCE_MANIFEST.json',{'status':'PASS_SOURCE_ACQUISITION_ONLY','repository':'google-research/google-research',
       'revision':REV,'resolution':'Read-only git ls-remote refs/heads/master, after connector returned branch name without SHA',
       'files':records,'source_file_network_attempts':attempts,'revision_metadata_network_attempts':2,
       'source_bytes':total,'elapsed_seconds':time.monotonic()-start,
       'model_calls':0,'source_modules_executed':0,'dependencies_installed':0,
       'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
except BaseException:
    dump(B/'ACQUISITION_FAILURE.json',{'status':'STOP_NO_RETRY','traceback':traceback.format_exc(),
       'completed_files':records,'network_file_attempts':attempts,'source_bytes':total,'retry':False})
    raise
