"""Verify evidence-bound manuscript revision; retain all earlier artifacts."""
import ast,difflib,hashlib,json,re,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    r=read(B/'RESULTS_v2.json');m=read(B/'SOURCE_MANIFEST_v2.json')
    assert r['status']=='PASS_SAVED_EVIDENCE_RECOUNT_NOT_NEW_EXPERIMENT'
    assert sha(B/'audit_saved_v2.py')==m['audit_code_sha256']
    assert all(sha(ROOT/p)==h for p,h in m['source_sha256'].items())
    cpu=ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v5'
    impl=read(cpu/'IMPLEMENTATION.json')
    assert all(sha(ROOT/p)==h for p,h in impl['source_sha256'].items())
    docs=['paper/MANUSCRIPT.md','paper/EVIDENCE_LEDGER.md','paper/NEXT_STAGE_REVIEW.md','paper/MECHANISM_STATUS_20261113.md','RESEARCH_ROUTE.md']
    changes=[];snapshots={}
    for name in docs:
        before=B/'before'/Path(name).name;after=ROOT/name
        snapshots[str(before.relative_to(ROOT))]=sha(before)
        changes.extend(difflib.unified_diff(before.read_text().splitlines(True),after.read_text().splitlines(True),fromfile='before/'+name,tofile=name))
    with (B/'REVISION.diff').open('x') as f:f.write(''.join(changes))
    old=(B/'before/MANUSCRIPT.md').read_text();new=(ROOT/'paper/MANUSCRIPT.md').read_text()
    def main_toy(text):return text[text.index('## 3. Environment'):text.index('## 6. Interpretation')]
    assert main_toy(old)==main_toy(new),'Toy mathematics or learning results changed'
    assert 'No GSM8K harness inference or training has run.' not in new
    assert '76 generations and four sequence-score replays' in new
    assert '80 independent tasks or three seed replications' in new
    assert r['diagnostics']['format']['arms']['P0']['unique_raw_texts']==1
    assert r['diagnostics']['format']['arms']['P1']['unique_raw_texts']==4
    assert r['diagnostics']['semantics']['arms']['VALUE']['length_terminations']==3
    assert r['initial_probe']['episodes']['query']['parent']['numeric_correct']==2
    assert r['initial_probe']['episodes']['query']['manual']['numeric_correct']==0
    assert r['initial_probe']['episodes']['query']['selected']['cache_hits']==4
    targets=[ROOT/n for n in docs]+[B/'REPORT.md',ROOT/'README.md']
    checked=[]
    for p in targets:
        for label,link in re.findall(r'\[([^\]]+)\]\(([^\s)]+)\)',p.read_text()):
            if link.startswith(('http:','https:','#','app:','plugin:')):continue
            target=(p.parent/link.split('#')[0]).resolve()
            # Historical docs can contain links outside this revision; check changed
            # paths into the new evidence directory and current CPU repair explicitly.
            if 'real_task_evidence_20261114' in str(target) or 'menu_footer_worker_cpu_v5' in str(target):
                assert target.exists(),str(p)+' broken link: '+link
                checked.append({'source':str(p.relative_to(ROOT)),'target':str(target.relative_to(ROOT))})
    for p in B.rglob('*.py'):ast.parse(p.read_text())
    audit={'status':'PASS_EVIDENCE_BOUND_REVISION','source_files_unchanged':len(m['source_sha256']),
      'CPU_implementation_pins_unchanged':len(impl['source_sha256']),'toy_sections_3_through_5_byte_content_unchanged':True,
      'snapshots':snapshots,'revised_document_sha256':{str(p.relative_to(ROOT)):sha(p) for p in targets},
      'local_new_evidence_links_checked':checked,'new_calls':r['new_calls'],
      'audit_attempts':{'attempt1':'KeyError in saved schema; preserved','attempt2':'PASS_RECOUNT; no new experiment'},
      'real_diagnostic_state':'AWAITING_USER_REVIEW','goal_completion_claimed':False}
    dump(B/'PUBLICATION_AUDIT.json',audit)
    files=sorted(p for p in B.rglob('*') if p.is_file());members={str(p.relative_to(B)):sha(p) for p in files}
    dest=B/'COMPLETE_EVIDENCE_REFRESH.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}==members
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':dest.name,'sha256':sha(dest),'bytes':dest.stat().st_size,'members':members,'lossless_members_verified':True})
    print({'status':audit['status'],'members':len(members),'zip_bytes':dest.stat().st_size,'new_calls':r['new_calls']},flush=True)
if __name__=='__main__':main()
