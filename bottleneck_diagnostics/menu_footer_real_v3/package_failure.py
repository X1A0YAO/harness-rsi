"""Post-stop preservation and failure archive only. No retry or model imports."""
import ast,hashlib,json,zipfile
from pathlib import Path
from factor_common import B,ROOT,read,sha,dump,verify
def main():
    design,impl=verify()
    error=None
    try:ast.parse((B/'cpu_integration.py').read_text())
    except SyntaxError as exc:error={'type':'SyntaxError','message':exc.msg,'line':exc.lineno,'offset':exc.offset}
    if error is None:raise RuntimeError('Expected frozen parse failure missing')
    absent={n:not (B/n).exists() for n in ('CPU_RESULTS.json','CPU_FAILURE.json','input_identity','cpu_execution','EXECUTION_SCOPE.json','REAL_AUTHORIZATION.json','RUN_START.json','REAL_ATTEMPT.json','real_execution','real_supervision')}
    if not all(absent.values()):raise RuntimeError('Unexpected execution artifact')
    prior=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1';a=read(prior/'EXECUTION_ARCHIVE.json')
    if sha(prior/a['archive'])!=a['sha256']:raise RuntimeError('Historical archive changed')
    for p,h in a['members'].items():
        if sha(prior/p)!=h:raise RuntimeError('Historical log changed: '+p)
    preserved={}
    for name in ('menu_footer_execution_v1','menu_footer_cpu_repair_v2'):
        for p in (ROOT/'bottleneck_diagnostics'/name).iterdir():
            if p.is_file():
                key=str(p.relative_to(ROOT))
                if sha(p)!=impl['source_sha256'][key]:raise RuntimeError('Old version changed: '+key)
                preserved[key]=sha(p)
    dump(B/'PRESERVATION_AUDIT.json',{'all_implementation_pins_unchanged':True,'pins_checked':len(impl['source_sha256']),
      'old_versions_files_unchanged':preserved,'prior_archive_members_checked':len(a['members']),'prior_archive_zip_unchanged':True,
      'model_weight_files_read':0,'model_weight_files_written':0,'post_stop_read_only_parse_diagnosis':error})
    dump(B/'TERMINAL_STATUS.json',{'status':'STOP_NO_RETRY_CPU_PARSE','CPU_launch_attempts':1,'CPU_retries':0,
      'CPU_controls_executed':0,'fixture_backend_calls':0,'tokenizer_loads':0,'model_loads':0,'model_requests':0,
      'GPU_calls':0,'backwards':0,'updates':0,'paid_API_calls':0,'memory_admission':'NOT_REACHED',
      'REAL_wall_budget':'NOT_STARTED','error':error,'unstarted_artifacts_absent':absent,
      'provenance':'Post-stop wrapper receipt from stderr; script did not execute its own failure handler'})
    paths=sorted(p for p in B.rglob('*') if p.is_file());members={str(p.relative_to(B)):sha(p) for p in paths}
    dest=B/'COMPLETE_FAILURE_LOGS.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=members:raise RuntimeError('Lossless archive failed')
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':dest.name,'sha256':sha(dest),'bytes':dest.stat().st_size,'members':members,'lossless_members_verified':True})
    print({'status':'PACKAGED_STOP_NO_RETRY_CPU_PARSE','members':len(members),'zip_bytes':dest.stat().st_size})
if __name__=='__main__':main()
