"""Read-only final mask/preservation/scope/ZIP audit. No extra tokenizer load."""
import hashlib,json,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def dump(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    manifest=read(B/'SOURCE_MANIFEST.json');pending=read(B/'PENDING_SCOPE.json');auth=read(B/'AUTHORIZATION_PENDING.json')
    assert auth['approved'] is False and auth['scope_sha256']==digest(pending)
    for p,h in {**manifest['source_sha256'],**pending['source_sha256']}.items():assert sha(ROOT/p)==h,p
    new=read(B/'PENDING_REQUESTS.json');assert digest(new)==pending['requests_sha256']
    c=pending['caps'];assert c['model_requests']==16 and c['output_tokens_including_EOS']==16*64 and c['root_fed_tokens']==32768+1024-16
    old=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1';qs=read(old/'real_execution/prepared_requests.json')
    assert all(q['policy']['eos_id'] not in q['policy']['suppress_ids'] for q in qs+new)
    preserved=read(old/'EXECUTION_ARCHIVE.json');assert sha(old/preserved['archive'])==preserved['sha256']
    for p,h in preserved['members'].items():assert sha(old/p)==h,p
    impl=read(old/'IMPLEMENTATION.json');assert digest(impl)=='0e3e679b1132aefcd175777ad9b9c9e6e3a47a62991d93995f140462a800ec77'
    for p,h in impl['source_sha256'].items():assert sha(ROOT/p)==h,p
    assert sha(ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/summary.json')=='b2a0aee1510e1426c086756adb42d389d89060c8953ca91b388f16fd858167e9'
    dump(B/'MASK_AND_PRESERVATION.json',{'status':'PASS','old_requests_EOS_unsuppressed':len(qs),'pending_requests_EOS_unsuppressed':len(new),
      'old_raw_file_hashes_checked':len(preserved['members']),'old_implementation_source_hashes_checked':len(impl['source_sha256']),
      'old_scores_and_long_run_summary_unchanged':True,'historical_tensor_content_rehashed':False,
      'new_tokenizer_model_GPU_task_scoring_calls':0,'pending_scope_sha256':digest(pending),'pending_approved':False})
    files=sorted(p for p in B.iterdir() if p.is_file() and p.suffix!='.zip');members={p.name:sha(p) for p in files}
    archive=B/'CPU_COMPLETE_LOGS.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:z.write(p,p.name)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==set(members)
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in members.items())
    size=sum(p.stat().st_size for p in B.rglob('*') if p.is_file());assert size+1024**2<16777216
    dump(B/'ARCHIVE_AUDIT.json',{'status':'PASS_PRESERVATION_AND_LOSSLESS_ARCHIVE','archive':archive.name,'archive_bytes':archive.stat().st_size,
      'archive_sha256':sha(archive),'members':members,'lossless_members_verified':True,'directory_bytes_before_receipt':size,
      'report_receipt_reserve':1024**2,'new_model_execution_approved':False})
    print({'archive_bytes':archive.stat().st_size,'directory_bytes':size,'pending_scope_sha256':digest(pending),
      'old_raw_files_preserved':len(preserved['members']),'new_model_GPU_calls':0})
if __name__=='__main__':main()
