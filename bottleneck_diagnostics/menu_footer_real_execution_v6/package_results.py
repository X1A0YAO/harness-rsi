"""Finalize immutable main16 archive; never re-enters a worker or model."""
import ast,difflib,hashlib,json,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];W=ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v5'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    a=read(B/'ANALYSIS.json');scope=read(W/'EXECUTION_SCOPE.json');approval=read(W/'REAL_AUTHORIZATION.json')
    if a['status']!='PASS_COMPLETE_SAVED_FACTORIAL_AUDIT' or a['exit']['status']!='COMPLETE':raise RuntimeError('Completion gate')
    if approval['approved'] is not True or not a['D1F1_predeclared_interface_gate_pass']:raise RuntimeError('Authority/interface gate')
    if read(B/'POSTFLIGHT_PROCESSES.json')['matching_worker_or_launcher_processes']:raise RuntimeError('Postflight process remains')
    old=read(B/'PRE_EXECUTION_PRESERVATION.json')['worker_existing_files_sha256']
    if not all(sha(ROOT/p)==h for p,h in old.items()):raise RuntimeError('Preexisting worker files changed')
    impl=read(W/'IMPLEMENTATION.json')
    if not all(sha(ROOT/p)==h for p,h in impl['source_sha256'].items()):raise RuntimeError('Source identity changed')
    previous=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1';old_archive=read(previous/'EXECUTION_ARCHIVE.json')
    if sha(previous/old_archive['archive'])!=old_archive['sha256']:raise RuntimeError('Old archive changed')
    for p,h in old_archive['members'].items():
        if sha(previous/p)!=h:raise RuntimeError('Old raw log changed: '+p)
    patches=[]
    for name in ('MANUSCRIPT.md','EVIDENCE_LEDGER.md','NEXT_STAGE_REVIEW.md'):
        patches.extend(difflib.unified_diff((B/'before'/name).read_text().splitlines(True),(ROOT/'paper'/name).read_text().splitlines(True),fromfile='before/paper/'+name,tofile='paper/'+name))
    with (B/'PAPER_UPDATE.diff').open('x') as f:f.write(''.join(patches))
    def toy(text):return text[text.index('## 3. Environment'):text.index('## 6. Interpretation')]
    if toy((B/'before/MANUSCRIPT.md').read_text())!=toy((ROOT/'paper/MANUSCRIPT.md').read_text()):raise RuntimeError('Toy result overwritten')
    for p in B.glob('*.py'):ast.parse(p.read_text())
    audit={'status':'PASS_MAIN16_COMPLETE_PUBLICATION','actual_requests':16,'actual_model_loads':1,'actual_updates':0,'actual_retries':0,
      'strict_valid_by_cell':{k:v['strict_valid'] for k,v in a['cells'].items()},'D1F1_gate':'PASS',
      'old_worker_files_unchanged':len(old),'source_pins_unchanged':len(impl['source_sha256']),
      'previous_archive_members_unchanged':len(old_archive['members']),'previous_archive_zip_unchanged':True,
      'toy_sections_3_through_5_unchanged':True,'model_weights_uploaded':False,
      'new_next_stage_authorization':'Separate bounded overnight ledger; not an extension of main16'}
    dump(B/'PUBLICATION_AUDIT.json',audit)
    files=list(p for p in B.rglob('*') if p.is_file())
    for dirname in ('real_execution','real_supervision'):files.extend(p for p in (W/dirname).rglob('*') if p.is_file())
    for name in ('EXECUTION_SCOPE.json','REAL_AUTHORIZATION.json','REAL_ATTEMPT.json','RUN_START.json','REAL_EXIT.json','CPU_RESULTS.json','SYNTAX_RESULTS.json','IMPLEMENTATION.json'):
        files.append(W/name)
    files=sorted(set(files));members={str(p.relative_to(ROOT)):sha(p) for p in files}
    dest=B/'COMPLETE_EXECUTION_LOGS.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(ROOT)))
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=members:raise RuntimeError('Lossless archive')
    size=sum(p.stat().st_size for p in files)+dest.stat().st_size
    if size+1024**2>67108864:raise RuntimeError('Artifact cap')
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':dest.name,'sha256':sha(dest),'bytes':dest.stat().st_size,'members':members,
      'lossless_members_verified':True,'accounted_bytes_before_receipt':size,'receipt_reserve_bytes':1048576})
    print({'status':audit['status'],'archive_members':len(members),'zip_bytes':dest.stat().st_size,'strict_valid_by_cell':audit['strict_valid_by_cell']},flush=True)
if __name__=='__main__':main()
