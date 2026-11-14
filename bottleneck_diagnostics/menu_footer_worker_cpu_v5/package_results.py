"""Post-CPU source preservation and lossless artifact archive. No worker retry."""
import difflib,hashlib,json,zipfile
from factor_common import B,ROOT,read,sha,dump,verify

def main():
    design,impl=verify();cpu=read(B/'CPU_RESULTS.json');syntax=read(B/'SYNTAX_RESULTS.json')
    if cpu['status']!='PASS_CPU_INTEGRATION' or syntax['status']!='PASS_ALL_NEW_AND_ACTIVE_DEPENDENCY_PYTHON':raise RuntimeError('CPU/syntax gate')
    if sha(B/'SYNTAX_RESULTS.json')!=impl['syntax_results_sha256']:raise RuntimeError('Syntax receipt changed')
    preserved={}
    for name in ('menu_footer_execution_v1','menu_footer_cpu_repair_v2','menu_footer_real_v3','menu_footer_worker_cpu_v4'):
        for p in (ROOT/'bottleneck_diagnostics'/name).iterdir():
            if p.is_file():
                key=str(p.relative_to(ROOT))
                if sha(p)!=impl['source_sha256'][key]:raise RuntimeError('Old version changed: '+key)
                preserved[key]=sha(p)
    old=ROOT/'bottleneck_diagnostics/menu_footer_real_v3'
    patch=''.join(''.join(difflib.unified_diff((old/name).read_text().splitlines(True),(B/name).read_text().splitlines(True),
      fromfile='menu_footer_real_v3/'+name,tofile='menu_footer_worker_cpu_v5/'+name)) for name in ('factor_common.py','factor_worker.py','factor_launch.py','consistency.py','cpu_integration.py'))
    with (B/'SOURCE_PATCH.diff').open('x') as f:f.write(patch)
    prior=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1';archive=read(prior/'EXECUTION_ARCHIVE.json')
    if sha(prior/archive['archive'])!=archive['sha256']:raise RuntimeError('Historical archive changed')
    for p,h in archive['members'].items():
        if sha(prior/p)!=h:raise RuntimeError('Historical log changed: '+p)
    absent={n:not (B/n).exists() for n in ('REAL_AUTHORIZATION.json','EXECUTION_SCOPE.json','REAL_ATTEMPT.json','RUN_START.json','real_execution','real_supervision','CPU_FAILURE.json')}
    if not all(absent.values()):raise RuntimeError('Unexpected REAL/failure artifact')
    dump(B/'PRESERVATION_AUDIT.json',{'all_implementation_pins_unchanged':True,'pins_checked':len(impl['source_sha256']),
      'old_versions_files_unchanged':preserved,'historical_archive_members_checked':len(archive['members']),
      'historical_archive_zip_unchanged':True,'REAL_and_failure_artifacts_absent':absent,
      'historical_model_weights_read':0,'historical_model_weights_written':0,'REAL_execution_authorized':False})
    files=sorted(p for p in B.rglob('*') if p.is_file());members={str(p.relative_to(B)):sha(p) for p in files}
    dest=B/'CPU_COMPLETE_LOGS.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=members:raise RuntimeError('Lossless archive verification')
    size=sum(p.stat().st_size for p in B.rglob('*') if p.is_file())
    if size+1024**2>16777216:raise RuntimeError('Artifact cap')
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':dest.name,'sha256':sha(dest),'bytes':dest.stat().st_size,'members':members,
      'lossless_members_verified':True,'directory_bytes_before_sync_receipt':size,'receipt_reserve_bytes':1048576})
    print({'status':'PACKAGED_CPU_ONLY','members':len(members),'zip_bytes':dest.stat().st_size,'directory_bytes':size},flush=True)
if __name__=='__main__':main()
