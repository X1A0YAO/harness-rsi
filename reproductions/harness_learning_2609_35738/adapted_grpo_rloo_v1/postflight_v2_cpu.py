"""Normalize Windows checkout EOL only when verifying original Git blobs."""
import hashlib,json,subprocess
from common import B,UP,read,dump

first=read(B/'POSTFLIGHT.json')
raw=subprocess.check_output(['git','-C',str(UP),'ls-tree','-rz','HEAD'],timeout=15)
exact=[];crlf=[];bad=[]
for entry in raw.split(b'\0'):
    if not entry:continue
    meta,name=entry.split(b'\t',1);mode,kind,want=meta.decode().split();path=name.decode()
    if kind!='blob':raise RuntimeError('Unexpected upstream tree entry')
    body=(UP/path).read_bytes()
    def blob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
    if blob(body)==want:exact.append(path)
    elif blob(body.replace(b'\r\n',b'\n'))==want:crlf.append(path)
    else:bad.append(path)
head=subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True,timeout=10).strip()
okay=not first['changed_frozen_files'] and not first['live_owned_worker_paths'] and not bad and head=='13946cdeb24057cb3fcdb95c62c6faec642679c7'
report={'status':'PASS' if okay else 'FAIL','model_process_cleanup_confirmed':not first['live_owned_worker_paths'],
        'changed_frozen_files':first['changed_frozen_files'],'upstream_commit':head,'upstream_raw_exact_files':exact,
        'upstream_CRLF_only_files':crlf,'upstream_other_differences':bad,
        'first_postflight_explanation':'WSL git reports Windows CRLF checkout dirty because its autocrlf setting differs; independent canonical Git blob comparison permits EOL only, changes no files/settings.',
        'additional_model_loads':0,'additional_model_requests':0,'additional_updates':0}
dump(B/'POSTFLIGHT_v2.json',report)
if not okay:raise RuntimeError('Canonical source/cleanup verification failed')
print('PASS;',len(exact),'raw-exact and',len(crlf),'CRLF-only original Git blobs;',len(bad),'other differences.')
