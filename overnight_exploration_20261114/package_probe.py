"""Lossless archive of a completed probe. No inference or ledger mutation."""
import argparse,ast,hashlib,json,zipfile
from pathlib import Path
N=Path(__file__).resolve().parent;ROOT=N.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def main(name):
    b=N/name;r=read(b/'ANALYSIS.json');impl=read(b/'IMPLEMENTATION.json')
    if r['exit']['status']!='COMPLETE' or r['controller']['status']!='COMPLETE':raise RuntimeError('Complete controller required')
    if any(sha(ROOT/p)!=h for p,h in impl['source_sha256'].items()):raise RuntimeError('Source changed')
    post=read(b/'postflight_processes.json')
    if post['other_python_workers']:raise RuntimeError('Postflight Python worker remains')
    if r['worker']['updates']!=0 or r['worker']['model_loads']!=1:raise RuntimeError('Probe work mismatch')
    for p in b.glob('*.py'):ast.parse(p.read_text())
    dump(b/'PUBLICATION_AUDIT.json',{'status':'PASS_COMPLETE_PROBE_ARCHIVE','probe':name,'run_status':'COMPLETE',
      'scientific_treatment_gate':r['treatment_gate_pass'],'source_pins_unchanged':len(impl['source_sha256']),
      'requests':r['worker']['high_level_requests'],'output_tokens':r['worker']['output_tokens'],'updates':0,'retries':0,
      'postflight_no_python_workers':True,'model_weights_uploaded':False})
    files=sorted(p for p in b.rglob('*') if p.is_file());members={str(p.relative_to(b)):sha(p) for p in files};dest=b/'COMPLETE_EXECUTION_LOGS.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(b)))
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=members:raise RuntimeError('Lossless archive')
    if sum(p.stat().st_size for p in b.rglob('*') if p.is_file())>16777216:raise RuntimeError('Artifact cap')
    dump(b/'EXECUTION_ARCHIVE.json',{'archive':dest.name,'bytes':dest.stat().st_size,'sha256':sha(dest),'members':members,'lossless_members_verified':True})
    print({'probe':name,'status':'PACKAGED_COMPLETE_PROBE','gate':r['treatment_gate_pass'],'members':len(members),'zip_bytes':dest.stat().st_size},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('probe');main(p.parse_args().probe)
