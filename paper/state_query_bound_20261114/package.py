"""Package saved bound and verify evidence-scoped manuscript changes, no new grid."""
import ast,difflib,gzip,hashlib,json,re,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    r=read(B/'RESULTS.json');a=read(B/'AUDIT.json');m=read(B/'SOURCE_MANIFEST.json')
    if r['status']!='PASS_STATE_QUERY_FAMILY_ORACLE_BOUND_NOT_LEARNING' or a['status']!='PASS_INDEPENDENT_SAVED_VERTEX_AUDIT':raise RuntimeError('Result gate')
    if not all(sha(ROOT/p)==h for p,h in m['source_sha256'].items()):raise RuntimeError('Source changed')
    if not all(p['queries_used']==0 and not p['beneficial_over_strong_cheap'] for p in r['panels']):raise RuntimeError('Result claim mismatch')
    cpu=ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v5';old_impl=read(cpu/'IMPLEMENTATION.json')
    if not all(sha(ROOT/p)==h for p,h in old_impl['source_sha256'].items()):raise RuntimeError('Old CPU source changed')
    for n in ('REAL_AUTHORIZATION.json','EXECUTION_SCOPE.json','REAL_ATTEMPT.json','RUN_START.json','real_execution'):
        if (cpu/n).exists():raise RuntimeError('Unexpected REAL diagnostic recovery')
    compressed={}
    for name in ('RESULTS.json','AUDIT.json'):
        raw=(B/name).read_bytes();dest=B/(name+'.gz');blob=gzip.compress(raw,mtime=0)
        with dest.open('xb') as f:f.write(blob)
        if gzip.decompress(blob)!=raw:raise RuntimeError('Gzip equality')
        compressed[name]={'raw_sha256':sha(B/name),'gzip_sha256':sha(dest),'roundtrip_equal':True}
    docs=('MANUSCRIPT.md','EVIDENCE_LEDGER.md','CREDIT_VARIANCE_AND_RESIDUAL.md');patches=[]
    for name in docs:
        patches.extend(difflib.unified_diff((B/'before'/name).read_text().splitlines(True),(ROOT/'paper'/name).read_text().splitlines(True),fromfile='before/paper/'+name,tofile='paper/'+name))
    with (B/'REVISION.diff').open('x') as f:f.write(''.join(patches))
    def toy(text):return text[text.index('## 3. Environment'):text.index('## 6. Interpretation')]
    if toy((B/'before/MANUSCRIPT.md').read_text())!=toy((ROOT/'paper/MANUSCRIPT.md').read_text()):raise RuntimeError('Historical toy changed')
    links=[]
    for p in [B/'REPORT.md',ROOT/'paper/MANUSCRIPT.md',ROOT/'paper/CREDIT_VARIANCE_AND_RESIDUAL.md',ROOT/'README.md']:
        for link in re.findall(r'\]\(([^\s)]+)\)',p.read_text()):
            if link.startswith(('http:','https:','#')):continue
            target=(p.parent/link.split('#')[0]).resolve()
            if str(B) in str(target):
                if not target.exists():raise RuntimeError('New broken link: '+link)
                links.append({'source':str(p.relative_to(ROOT)),'target':str(target.relative_to(ROOT))})
    for p in B.glob('*.py'):ast.parse(p.read_text())
    publication={'status':'PASS_STATE_QUERY_BOUND_PUBLICATION','source_checks_unchanged':True,
      'old_CPU_implementation_pins_unchanged':len(old_impl['source_sha256']),'pending_REAL_not_started':True,
      'vertices_retained':90720,'grid_products_checked_not_all_values_saved':3543750,'panels':70,
      'no_query_optimum_panels':sum(p['queries_used']==0 for p in r['panels']),
      'raw_gzip':compressed,'links_checked':links,'toy_sections_3_through_5_unchanged':True,
      'snapshots':{str(p.relative_to(ROOT)):sha(p) for p in (B/'before').glob('*')},
      'model_reward_tokenizer_GPU_backward_update_paid_API_calls':0,'run_authorization':False}
    dump(B/'PUBLICATION_AUDIT.json',publication)
    files=sorted(p for p in B.rglob('*') if p.is_file());members={str(p.relative_to(B)):sha(p) for p in files}
    dest=B/'COMPLETE_BOUND_LOGS.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=members:raise RuntimeError('Lossless archive verification')
    size=sum(p.stat().st_size for p in B.rglob('*') if p.is_file())
    if size+1024**2>12*1024**2:raise RuntimeError('Artifact cap with receipt reserve')
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':dest.name,'bytes':dest.stat().st_size,'sha256':sha(dest),'members':members,
      'lossless_members_verified':True,'directory_bytes_before_receipt':size,'receipt_reserve_bytes':1048576})
    print({'status':publication['status'],'members':len(members),'zip_bytes':dest.stat().st_size,'directory_bytes':size,'new_model_training_reward_calls':0},flush=True)
if __name__=='__main__':main()
