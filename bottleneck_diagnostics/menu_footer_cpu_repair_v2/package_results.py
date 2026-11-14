"""Post-check preservation audit and lossless archive; no tokenizer/model imports."""
import difflib,hashlib,json,zipfile
from factor_common import B,ROOT,read,sha,dump,verify
def main():
    design,impl=verify();cpu=read(B/'CPU_RESULTS.json')
    if cpu['status']!='PASS_CPU_INTEGRATION':raise RuntimeError('CPU gate')
    old=ROOT/'bottleneck_diagnostics/menu_footer_execution_v1'
    preserved={str(p.relative_to(ROOT)):sha(p) for p in old.iterdir() if p.is_file()}
    if any(impl['source_sha256'].get(p)!=h for p,h in preserved.items()):raise RuntimeError('Old failure changed')
    prior=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1';archive=read(prior/'EXECUTION_ARCHIVE.json')
    if sha(prior/archive['archive'])!=archive['sha256']:raise RuntimeError('Old archive changed')
    for p,h in archive['members'].items():
        if sha(prior/p)!=h:raise RuntimeError('Old log changed: '+p)
    patch=''.join(''.join(difflib.unified_diff((old/name).read_text().splitlines(True),(B/name).read_text().splitlines(True),
      fromfile='menu_footer_execution_v1/'+name,tofile='menu_footer_cpu_repair_v2/'+name))
      for name in ('factor_common.py','factor_worker.py','cpu_integration.py'))
    with (B/'SOURCE_PATCH.diff').open('x') as f:f.write(patch)
    forbidden=('REAL_AUTHORIZATION.json','REAL_ATTEMPT.json','EXECUTION_SCOPE.json','RUN_START.json','real_execution','real_supervision','CPU_FAILURE.json')
    absent={n:not (B/n).exists() for n in forbidden}
    if not all(absent.values()):raise RuntimeError('Unexpected REAL/failure artifact')
    dump(B/'PRESERVATION_AUDIT.json',{'all_implementation_pins_unchanged':True,'pins_checked':len(impl['source_sha256']),
      'old_failure_files_unchanged':preserved,'prior_archive_members_unchanged':len(archive['members']),
      'prior_archive_zip_unchanged':True,'REAL_artifacts_and_CPU_failure_absent':absent,
      'historical_weight_files_read':0,'historical_weight_files_written':0,
      'CPU_results_not_model_results':True})
    paths=sorted(p for p in B.rglob('*') if p.is_file());members={str(p.relative_to(B)):sha(p) for p in paths}
    archive_path=B/'CPU_COMPLETE_LOGS.zip'
    with zipfile.ZipFile(archive_path,'x',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(archive_path) as z:
        if z.testzip() is not None or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=members:raise RuntimeError('Lossless archive verification')
    size=sum(p.stat().st_size for p in B.rglob('*') if p.is_file())
    if size+1024**2>16777216:raise RuntimeError('Artifact cap')
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':archive_path.name,'bytes':archive_path.stat().st_size,'sha256':sha(archive_path),
      'members':members,'lossless_members_verified':True,'directory_bytes_before_receipt':size,'report_receipt_reserve':1048576})
    print({'status':'PACKAGED_PASS_CPU_ONLY','members':len(members),'zip_bytes':archive_path.stat().st_size,'total_bytes':size})
if __name__=='__main__':main()
