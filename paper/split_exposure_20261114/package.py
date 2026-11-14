"""Lossless package and evidence-scoped revision validation, without executing a runner."""
import ast,difflib,gzip,hashlib,json,re,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    r=read(B/'RESULTS.json');manifest=read(B/'SOURCE_MANIFEST.json')
    if r['status']!='PASS_METADATA_EXPOSURE_AND_OFFLINE_CONTRACT':raise RuntimeError('Audit gate')
    if not all(sha(ROOT/p)==h for p,h in manifest['source_sha256'].items()):raise RuntimeError('Source changed')
    cpu=ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v5';impl=read(cpu/'IMPLEMENTATION.json')
    if not all(sha(ROOT/p)==h for p,h in impl['source_sha256'].items()):raise RuntimeError('CPU implementation changed')
    for n in ('REAL_AUTHORIZATION.json','EXECUTION_SCOPE.json','REAL_ATTEMPT.json','RUN_START.json','real_execution'):
        if (cpu/n).exists():raise RuntimeError('Unexpected REAL diagnostic recovery')
    compressed={}
    for name in ('INVENTORY.json','ACCESS_MATRIX.json'):
        raw=(B/name).read_bytes();dest=B/(name+'.gz');data=gzip.compress(raw,mtime=0)
        with dest.open('xb') as f:f.write(data)
        if gzip.decompress(data)!=raw:raise RuntimeError('Lossless gzip')
        compressed[name]={'raw_sha256':sha(B/name),'gzip_sha256':sha(dest),'raw_bytes':len(raw),'gzip_bytes':len(data),'roundtrip_equal':True}
    before=(B/'before/MANUSCRIPT.md').read_text();after=(ROOT/'paper/MANUSCRIPT.md').read_text()
    def toy(text):return text[text.index('## 3. Environment'):text.index('## 6. Interpretation')]
    if toy(before)!=toy(after):raise RuntimeError('Toy mathematics/results changed')
    patches=[]
    docs=('MANUSCRIPT.md','EVIDENCE_LEDGER.md','NEXT_STAGE_REVIEW.md')
    for name in docs:
        patches.extend(difflib.unified_diff((B/'before'/name).read_text().splitlines(True),(ROOT/'paper'/name).read_text().splitlines(True),fromfile='before/paper/'+name,tofile='paper/'+name))
    with (B/'REVISION.diff').open('x') as f:f.write(''.join(patches))
    links=[]
    for p in [B/'REPORT.md',ROOT/'paper/MANUSCRIPT.md',ROOT/'paper/NEXT_STAGE_REVIEW.md',ROOT/'README.md']:
        for link in re.findall(r'\]\(([^\s)]+)\)',p.read_text()):
            if link.startswith(('https:','http:','#')):continue
            target=(p.parent/link.split('#')[0]).resolve()
            if str(B) in str(target):
                if not target.exists():raise RuntimeError('New broken link: '+link)
                links.append({'source':str(p.relative_to(ROOT)),'target':str(target.relative_to(ROOT))})
    for p in B.glob('*.py'):ast.parse(p.read_text())
    audit={'status':'PASS_SCOPED_ACCESS_PUBLICATION','recorded_generations':76,'distinct_pilot_IDs':8,'candidate_official_test_IDs_observed':0,
      'access_decisions':2464,'allow':252,'deny':2212,'adversarial_rejections':6,'source_pins_unchanged':len(manifest['source_sha256']),
      'old_CPU_implementation_pins_unchanged':len(impl['source_sha256']),'pending_REAL_not_started':True,
      'raw_gzip':compressed,'new_links_checked':links,'toy_sections_3_through_5_unchanged':True,
      'snapshots':{str(p.relative_to(ROOT)):sha(p) for p in (B/'before').glob('*')},
      'model_loads':0,'GPU_calls':0,'task_scores':0,'updates':0,'run_authorization':False,
      'limitations':'Metadata exposure and trusted-controller API contract only; not arbitrary-content isolation, sandboxing, decontamination or OOD evidence'}
    dump(B/'PUBLICATION_AUDIT.json',audit)
    files=sorted(p for p in B.rglob('*') if p.is_file());members={str(p.relative_to(B)):sha(p) for p in files}
    dest=B/'COMPLETE_ACCESS_AUDIT.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=members:raise RuntimeError('Lossless archive verification')
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':dest.name,'sha256':sha(dest),'bytes':dest.stat().st_size,'members':members,'lossless_members_verified':True})
    print({'status':audit['status'],'members':len(members),'zip_bytes':dest.stat().st_size,'model_loads':0,'GPU_calls':0,'updates':0},flush=True)
if __name__=='__main__':main()
