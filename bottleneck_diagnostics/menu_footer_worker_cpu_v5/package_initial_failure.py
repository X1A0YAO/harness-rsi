"""Archive the earlier CPU isolation failure before preparing the next version."""
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
B=ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v4'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2)
def main():
    failed=json.loads((B/'CPU_FAILURE.json').read_text());impl=json.loads((B/'IMPLEMENTATION.json').read_text())
    for p,h in impl['source_sha256'].items():
        if sha(ROOT/p)!=h:raise RuntimeError('Frozen source changed: '+p)
    dump(B/'TERMINAL_STATUS.json',{'status':'CPU_ISOLATION_CHECK_FAILED_PRESERVED','CPU_attempts':1,'retry_in_same_directory':False,
      'syntax_status':'PASS_53_FILES','controls_passed':len(failed['controls_passed']),'CPU_tokenizer_loads':1,
      'main_mock_calls':16,'fault_injection_mock_calls':3,'expired_mock_calls':0,'fake_counter_callbacks':1,
      'REAL_worker_stub_model_loader_callbacks':1,'REAL_worker_stub_backend_calls':0,
      'real_model_loads':0,'real_GPU_calls':0,'updates':0,'backwards':0,'paid_API_calls':0,
      'memory_admission':'NOT_RUN','cause':'Trace import reached torch; blocked by CPU import guard',
      'continuation':'Current request authorizes completing CPU repair. New v5 preserves this failure and isolates stdlib logging; no real model diagnostic recovery.'})
    files=sorted(p for p in B.rglob('*') if p.is_file());members={str(p.relative_to(B)):sha(p) for p in files}
    dest=B/'CPU_FAILURE_LOGS.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=members:raise RuntimeError('Archive verification')
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':dest.name,'sha256':sha(dest),'members':members,'bytes':dest.stat().st_size,'lossless_members_verified':True})
    print({'status':'PRESERVED_INITIAL_CPU_FAILURE','members':len(members),'bytes':dest.stat().st_size},flush=True)
if __name__=='__main__':main()
