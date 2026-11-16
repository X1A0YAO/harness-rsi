"""Final CPU-only audit of report inputs and frozen sources after deadline stop."""
import ast,json
from fm_common import B,ROOT,read,save,sha,verify
def main():
    imp=verify();a=read(B/'ANALYSIS.json');f=read(B/'real_execution/worker_failure.json')
    assert f['counters']['updates']==f['counters']['parameter_backwards']==0
    assert f['runtime_attempts']['optimizer_constructions']==f['runtime_attempts']['optimizer_step_attempts']==0
    assert a['paired']['terminal_full_minus_initial_full']['common_n']==48
    assert a['paired']['terminal_full_minus_initial_full']['net']==0
    assert a['postflight']['no_matching_process_observed']
    assert a['cleanup_at_original_closeout']=='UNCONFIRMED'
    assert a['evaluation_complete'] is False
    assert a['counter']['Executor_requests']==557
    assert len(list((B/'real_execution').glob('response_*.json')))==556
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    old=B.parent/'eval64_frozen_role_cpu_20261116_v2'
    for p,h in read(old/'IMPLEMENTATION.json')['source_sha256'].items():assert sha(ROOT/p)==h
    source=B.parent/'eval64_frozen_20261116_v1'
    archive=read(source/'publication/ARCHIVE.json')
    for r in archive['members']:assert sha(ROOT/r['path'])==r['sha256']
    for key,r in read(B/'ADAPTER_SOURCES.json').items():assert sha(ROOT/r['path'])==r['file_sha256']
    save(B/'FINAL_AUDIT.json',{'status':'PASS_READ_ONLY_PARTIAL_REPORT_AUDIT_NOT_COMPLETE_EVALUATION','frozen_sources_verified':len(imp['source_sha256']),'prior_failure_archive_members_preserved':len(archive['members']),'source_adapters_unchanged':True,'primary_common_n':48,'primary_net':0,'query_evaluation_complete':False,'original_cleanup_unconfirmed_preserved':True,'postflight_no_matching_process_observed':True,'new_GPU_operations':0,'new_model_loads':0,'new_parameter_updates':0})
    print('PASS final partial-report audit; does not certify complete evaluation or original cleanup')
if __name__=='__main__':main()
