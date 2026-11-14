"""Post-stop, stdlib-only source audit/archive; never imports or reruns the worker."""
import ast,datetime,hashlib,json,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
def main():
    impl=read(B/'IMPLEMENTATION.json');failure=read(B/'CPU_FAILURE.json')
    if failure['status']!='STOP_NO_RETRY_CPU_INTEGRATION':raise RuntimeError('Not the stopped CPU attempt')
    checks={p:sha(ROOT/p)==h for p,h in impl['source_sha256'].items()}
    if not all(checks.values()):raise RuntimeError('Source preservation failed')
    old=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1'
    archive=read(old/'EXECUTION_ARCHIVE.json')
    prior_members={p:sha(old/p)==h for p,h in archive['members'].items()}
    prior_zip_ok=sha(old/archive['archive'])==archive['sha256']
    if not all(prior_members.values()) or not prior_zip_ok:raise RuntimeError('Historical archive changed')
    design=ROOT/'bottleneck_diagnostics/display_boundary_audit_v1'
    syntax=ast.parse((design/'build_factorial.py').read_text())
    conditions=next(n.value for n in ast.walk(syntax) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='conditions' for t in n.targets))
    pairs=ast.literal_eval(conditions)
    frozen=read(design/'PENDING_PROMPT_DIFFS.json')
    # Demonstrates representation mismatch only, without tokenizer/load/generation.
    native_order=pairs
    frozen_order=frozen[0]['condition_order']
    if native_order==frozen_order or json.loads(json.dumps(native_order))!=frozen_order:raise RuntimeError('Static witness does not hold')
    dump(B/'READ_ONLY_SOURCE_AUDIT.json',{
      'kind':'STATIC_POST_STOP_AUDIT_NOT_CPU_SUITE_RETRY','tokenizer_loads':0,'model_loads':0,'GPU_calls':0,
      'condition_order_runtime_pair_type':type(native_order[0]).__name__,
      'condition_order_JSON_pair_type':type(frozen_order[0]).__name__,
      'native_direct_equality':native_order==frozen_order,
      'JSON_normalized_witness_equality':json.loads(json.dumps(native_order))==frozen_order,
      'catalogue_items_source':'items=[(k,text) ...], also runtime tuples / persisted JSON lists',
      'error_check':'factor_common.prepared compares regenerated Python objects directly with json.loads snapshots',
      'limitation':'Actual regenerated planned/proofs were not persisted before failure. No assertion that token IDs matched or that type mismatch was the only difference.',
      'source_checks':checks,'historical_archive_members_checked':len(prior_members),
      'historical_archive_all_members_unchanged':all(prior_members.values()),'historical_archive_zip_unchanged':prior_zip_ok,
      'long_training_summary_sha256':sha(ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/summary.json'),
      'historical_weights_rehashed':False,'historical_weight_files_written':0})
    forbidden=['CPU_RESULTS.json','EXECUTION_SCOPE.json','REAL_AUTHORIZATION.json','REAL_ATTEMPT.json','RUN_START.json','real_execution','real_supervision']
    absent={n:not (B/n).exists() for n in forbidden}
    if not all(absent.values()):raise RuntimeError('Unexpected execution artifact')
    dump(B/'TERMINAL_STATUS.json',{'status':'STOP_NO_RETRY_CPU_INTEGRATION','CPU_attempts':1,'CPU_retries':0,
      'completed_CPU_controls':len(failure['controls_passed']),'CPU_tokenizer_loads':1,'REAL_tokenizer_loads':0,
      'model_loads':0,'model_requests':0,'model_forwards':0,'fixture_backend_calls':0,'GPU_calls':0,
      'backwards':0,'updates':0,'paid_API_calls':0,'memory_admission':'NOT_REACHED','REAL_wall_budget':'NOT_STARTED',
      'not_started_artifacts_absent':absent,'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'no_automatic_repair_or_retry':True})
    files=sorted(p for p in B.iterdir() if p.is_file())
    zip_path=B/'COMPLETE_FAILURE_LOGS.zip'
    members={p.name:sha(p) for p in files}
    with zipfile.ZipFile(zip_path,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.name)
    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() is not None or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=members:raise RuntimeError('Lossless archive verification failed')
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':zip_path.name,'bytes':zip_path.stat().st_size,'sha256':sha(zip_path),
      'members':members,'lossless_members_verified':True,'no_GPU_results':True})
    print({'status':'PACKAGED_CPU_FAILURE_NO_RETRY','members':len(members),'bytes':zip_path.stat().st_size})
if __name__=='__main__':main()
