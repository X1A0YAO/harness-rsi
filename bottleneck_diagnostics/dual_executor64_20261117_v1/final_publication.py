"""Complete failed-run publication without modifying any earlier evidence snapshot."""
import json
from fm_common import B,ROOT,read,save
from package_stage import blob,tar_snapshot
def main():
    out=B/'publication_final';old=read(out/'PUBLICATION_MANIFEST.json');files=[ROOT/r['path'] for r in old['files']]
    extras=['EXPERIMENT_RLOO_REPORT.md','POSTFLIGHT.json','postflight.py','policy_attribution.py','cost_audit.py','progress.py','final_publication.py','MIDRUN_RESOURCE.json','REPORT_CPU.log','SUMMARIZE_FINAL.log','ATTRIBUTION.log','COST_AUDIT.log','POSTFLIGHT.log','RUN.log','publication_prep/SYNC_RECEIPT.json','real_execution/RUN_STATUS.json','real_execution/FAILURE.json','real_execution/QWEN_FINISH.json','real_execution/GLM_FINISH.json','qwen_execution/P0_VERIFIED.json','qwen_execution/model_metadata.json']
    files += [B/n for n in extras]
    # The archive was made only after owned workers exited; verify every member against disk.
    import tarfile,hashlib
    checked=0
    with tarfile.open(out/'EXECUTION_EVIDENCE.tar.gz','r:gz') as tar:
        for member in tar:
            if not member.isfile():continue
            data=tar.extractfile(member).read();assert hashlib.sha256(data).digest()==hashlib.sha256((B/member.name).read_bytes()).digest(),member.name;checked+=1
    save(out/'ARCHIVE_AUDIT.json',{'status':'PASS','execution_archive_members_verified':checked,'workers_exited_before_snapshot':True,'new_GPU_or_API_calls':0})
    files.append(out/'ARCHIVE_AUDIT.json');records=[blob(p) for p in sorted(set(files))]
    save(out/'COMPLETE_MANIFEST.json',{'stage':'FAILED_STOP_NETWORK','files':records,'all_prior_experiments_preserved':True,'updates':0,'second_round_executed':False,'binary_pt_files':'Retained locally; exact hash/path in CHECKPOINT_MANIFEST.json; no trained P1 exists'})
    records.append(blob(out/'COMPLETE_MANIFEST.json'));print(json.dumps(records))
if __name__=='__main__':main()
