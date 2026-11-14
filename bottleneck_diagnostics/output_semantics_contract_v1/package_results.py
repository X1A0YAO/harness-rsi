"""One saved-data preservation/ZIP audit; no tokenizer or model initialization."""
import hashlib,json,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    manifest=read(B/'SOURCE_MANIFEST.json');cpu=read(B/'CPU_RESULTS.json')
    for p,h in manifest['source_sha256'].items():assert sha(ROOT/p)==h,p
    pending=read(B/'PENDING_SCOPE.json');auth=read(B/'AUTHORIZATION_PENDING.json')
    assert auth['approved'] is False and auth['scope_sha256']==digest(pending)
    for p,h in pending['source_sha256'].items():assert sha(ROOT/p)==h,p
    assert digest(read(B/'PENDING_REQUESTS.json'))==pending['requests_sha256']==cpu['pending_requests_sha256']
    c=pending['caps'];assert c['total_model_requests']==16 and c['output_tokens_including_EOS']==16*64==1024
    assert c['root_fed_token_upper_bound']==32768+1024-16 and c['backwards']==c['updates']==c['paid_API_calls']==0
    old=ROOT/'bottleneck_diagnostics/format_proposer_probe_v1';old_manifest=read(old/'EXECUTION_ARCHIVE.json')
    assert sha(old/old_manifest['archive'])==old_manifest['sha256']
    for p,h in old_manifest['members'].items():assert sha(old/p)==h,p
    old_impl=read(old/'IMPLEMENTATION.json');assert digest(old_impl)=='fff4873458002f168ec4e026075c6eff97fc0e27315f8c266855ae679b880b95'
    for p,h in old_impl['source_sha256'].items():assert sha(ROOT/p)==h,p
    assert sha(ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/summary.json')=='b2a0aee1510e1426c086756adb42d389d89060c8953ca91b388f16fd858167e9'
    files=sorted(p for p in B.iterdir() if p.is_file() and p.suffix!='.zip')
    members={p.name:sha(p) for p in files};archive=B/'CPU_COMPLETE_LOGS.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:z.write(p,p.name)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==set(members)
        assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in members.items())
    total=sum(p.stat().st_size for p in B.rglob('*') if p.is_file());assert total+1024**2<16777216
    dump(B/'ARCHIVE_AUDIT.json',{'status':'PASS_PRESERVATION_PENDING_SCOPE_AND_ARCHIVE','archive':archive.name,
      'archive_bytes':archive.stat().st_size,'archive_sha256':sha(archive),'members':members,
      'lossless_members_verified':True,'old_execution_raw_files_preserved':len(old_manifest['members']),
      'old_implementation_files_preserved':len(old_impl['source_sha256']),'old_tensor_content_rehashed':False,
      'old_long_run_summary_unchanged':True,'all_directory_bytes_before_receipt':total,'reserved_report_receipt_bytes':1024**2,
      'pending_scope_sha256':digest(pending),'new_model_diagnostic_approved':False,
      'model_tokenizer_GPU_training_paid_API_calls_in_packaging':0})
    print(json.dumps({'status':'PASS','archive_bytes':archive.stat().st_size,'total_bytes':total,
      'pending_scope_sha256':digest(pending),'old_raw_files_preserved':len(old_manifest['members'])}))
if __name__=='__main__':main()
