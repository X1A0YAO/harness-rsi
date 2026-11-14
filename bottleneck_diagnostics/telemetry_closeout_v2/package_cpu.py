"""Read-only preservation audit and lossless CPU logs; no hardware calls."""
import hashlib,json,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2)
def archive(path,files,base):
    members={str(p.relative_to(base)):sha(p) for p in files}
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:z.write(p,str(p.relative_to(base)))
    with zipfile.ZipFile(path) as z:
        assert set(z.namelist())==set(members)
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in members.items())
    return {'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':sha(path),'members':members}
def main():
    old=ROOT/'overnight_exploration_20261113/frozen_pilot_ready_v1'
    preserved=json.loads((old/'real_authorization_20261114/ARCHIVE.json').read_text())
    assert sha(old/preserved['archive'])==preserved['sha256']=='fecb983840acff8614cc054876f5b4ca75237696cb77da27288caedff3f57036'
    for n,h in preserved['members'].items():assert sha(old/n)==h,n
    assert sha(ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/summary.json')=='b2a0aee1510e1426c086756adb42d389d89060c8953ca91b388f16fd858167e9'
    cpu=json.loads((B/'CPU_RESULTS.json').read_text());assert cpu['status']=='PASS_CPU_ONLY'
    files=sorted(p for p in (B/'cpu_cases').rglob('*') if p.is_file())
    files += [B/x for x in ('cpu.log','CPU_RESULTS.json','CPU_SCOPE.md','closeout.py','launch_v2.py','cpu_checks.py','REPORT.md')]
    result=archive(B/'CPU_CHECK_LOGS.zip',files,B)
    size=sum(p.stat().st_size for p in B.rglob('*') if p.is_file())
    assert size<16*1024**2
    dump(B/'PRESERVATION_AND_ARCHIVE.json',{'status':'PASS_SAVED_ARTIFACT_PRESERVATION_AND_ARCHIVE',
      'old_real_raw_file_hashes_checked':len(preserved['members']),'old_real_archive_sha256':preserved['sha256'],
      'old_launch_sha256':cpu['original_launch_sha256'],'old_long_run_summary_unchanged':True,
      'old_tensor_content_rehashed':False,'old_weights_not_read_or_modified_by_this_task':True,
      'new_CPU_archive':result,'repair_directory_bytes_before_receipt':size,
      'model_tokenizer_GPU_training_paid_API_calls':0})
    d=ROOT/'bottleneck_diagnostics/format_proposer_probe_v1'
    files=sorted(p for p in (d/'draft_001').rglob('*') if p.is_file())
    files += [d/x for x in ('DESIGN_CHECKS.json','DESIGN_CHECKS_V2.json','prepare.log','design_checks.log','DRAFT_NOTES.md')]
    record=archive(d/'DESIGN_RECORDS.zip',files,d)
    dump(d/'DESIGN_ARCHIVE.json',record)
    print(json.dumps({'CPU_archive_bytes':result['bytes'],'old_raw_files_preserved':len(preserved['members']),
      'repair_bytes':size,'design_archive_bytes':record['bytes'],'new_hardware_or_model_calls':0}))
if __name__=='__main__':main()
