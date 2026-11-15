"""Lossless A/B evidence archive; no model work or original-data mutation."""
import ast,json,hashlib,zipfile,time
from pathlib import Path
from utility_common import B,ROOT,read,sha,dump,verify
def main():
    impl=verify();analysis=read(B/'ANALYSIS.json');exit_info=read(B/'REAL_EXIT.json');post=read(B/'postflight_processes.json')
    if exit_info['status']!='COMPLETE' or post['other_python_workers']:raise RuntimeError('Incomplete cleanup/accounting')
    if not read(B/'real_supervision/supervisor.json')['cleanup']['confirmed_no_live_owned']:raise RuntimeError('Unconfirmed owned cleanup')
    other=ROOT/'bottleneck_diagnostics/training_numerics_cpu_20261115_v1';old=ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v1'
    paths=sorted(p for folder in (old,B,other) for p in folder.rglob('*') if p.is_file() and p.name not in ('COMPLETE_DIAGNOSTIC_LOGS.zip','EXECUTION_ARCHIVE.json','SYNC_RECEIPT.json','package.log'))
    for p in paths:
        if p.suffix=='.py':ast.parse(p.read_text())
        if p.suffix in ('.pt','.safetensors','.npy','.bin'):raise RuntimeError('No model/gradient array archive')
    if sum(p.stat().st_size for p in paths)>536870912:raise RuntimeError('512MiB artifact cap')
    members={str(p.relative_to(ROOT)):sha(p) for p in paths};dest=B/'COMPLETE_DIAGNOSTIC_LOGS.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,str(p.relative_to(ROOT)))
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=members:raise RuntimeError('Lossless archive mismatch')
    if dest.stat().st_size+sum(p.stat().st_size for p in paths)>536870912:raise RuntimeError('Artifact cap with archive')
    dump(B/'EXECUTION_ARCHIVE.json',{'status':'PASS_COMPLETE_LOSSLESS_A_B_ARCHIVE','archive':dest.name,'bytes':dest.stat().st_size,'sha256':sha(dest),'members':members,
      'source_pins_unchanged':len(impl['source_sha256']),'A_run_complete':True,'A_requests':analysis['worker']['high_level_requests'],
      'A_output_tokens':analysis['worker']['output_tokens'],'B_GPU_executed':False,'updates':0,'model_weights_uploaded':False})
    dump(B/'PUBLICATION_AUDIT.json',{'status':'PASS_NEW_TASK_PILOT_AND_CPU_NUMERICS_ARCHIVE','archive_sha256':sha(dest),'model_retries':0,
      'interface_screen_pass':analysis['interface_screen_pass'],'exploratory_signal':analysis['exploratory_H2_signal'],'A_queries_are_development_now':True,
      'B_CPU_pass_does_not_fix_NF4':True,'formal_training_started':False,'postflight_no_python_workers':True,'old_failures_preserved':True})
    print({'status':'COMPLETE_ARCHIVE_VERIFIED','members':len(members),'zip_bytes':dest.stat().st_size},flush=True)
if __name__=='__main__':main()
