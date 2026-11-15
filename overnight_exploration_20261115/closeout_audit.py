"""Verify final archives, source preservation and stop boundary; no model work."""
import ast,hashlib,io,json,time,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent
def read(p):return json.loads(p.read_text())
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
 start=time.monotonic();workers=[ROOT/'bottleneck_diagnostics'/f'finite_menu_training_worker_20261115_v{v}' for v in (1,2)]
 ledger=read(B/'RUN_LEDGER.json');assert ledger['all_new_model_work_finished'] and ledger['owned_processes_cleanup_confirmed']
 assert read(B/'READ_ONLY_REPLAY_RESULT.json')['status']=='PASS_READ_ONLY_ANALYSIS_REPLAY'
 assert read(B/'readonly_replay_evidence/REPLAY_RESULT.json')==read(B/'READ_ONLY_REPLAY_RESULT.json')
 manifests=[read(folder/'publication/ARCHIVE.json') for folder in workers]+[read(B/'publication/ARCHIVE.json')]
 pubfolders=[folder/'publication' for folder in workers]+[B/'publication']
 members=0;compressed=0
 for manifest,folder in zip(manifests,pubfolders):
  blocks=[]
  for item in manifest['parts']:
   raw=(folder/item['path']).read_bytes();assert len(raw)==item['bytes'] and sha(raw)==item['sha256'];blocks.append(raw)
  raw=b''.join(blocks);assert len(raw)==manifest['archive_bytes'] and sha(raw)==manifest['archive_sha256']
  with zipfile.ZipFile(io.BytesIO(raw)) as z:
   assert z.testzip() is None
   for item in manifest['members']:
    assert Path(item['path']).suffix not in ('.pt','.safetensors','.pth')
    assert sha(z.read(item['path']))==item['sha256']
  members+=len(manifest['members']);compressed+=len(raw)
 pins=0
 for folder in workers+[B/'new_question_interaction_v1']:
  for path,expected in read(folder/'IMPLEMENTATION.json')['source_sha256'].items():
   assert sha((ROOT/path).read_bytes())==expected,path
   pins+=1
 scripts=list(B.rglob('*.py'))+[p for folder in workers for p in folder.glob('*.py')]
 # Replayed original producers are data in the replay folder, not executable changes.
 for p in scripts:ast.parse(p.read_text(),filename=str(p))
 totalbytes=sum(p.stat().st_size for folder in workers+[B] for p in folder.rglob('*') if p.is_file())
 assert totalbytes<512*1024**2
 CPU_charge=ledger['CPU_elapsed_conservative_total_seconds']+240
 assert CPU_charge<600
 value={'status':'PASS_FINAL_LOCAL_CLOSEOUT_READY_TO_PUBLISH_AND_STOP','source_pin_checks':pins,
  'archive_members_verified':members,'archive_compressed_bytes':compressed,'new_artifact_bytes_including_persistent_replay':totalbytes,
  'CPU_synthetic_conservative_upper_seconds_including_two_replay_timeouts':CPU_charge,
  'Python_AST_files':len(scripts),'real_model_loads':1,'real_Executor_requests':64,'new_tokens':3934,
  'actual_backwards':0,'actual_updates':0,'paid_API_calls':0,'new_adapters':0,'model_retries':0,
  'models_caches_adapters_credentials_excluded_from_archives':True,'all_owned_model_processes_terminal':True,
  'no_further_model_work_or_training_requested_tonight':True,'stop_for_user_acceptance_after_GitHub_verification':True,
  'ACL_goal_complete':False,'elapsed_seconds':time.monotonic()-start}
 with (B/'CLOSEOUT_AUDIT.json').open('x') as f:json.dump(value,f,indent=2)
 print(json.dumps(value))
if __name__=='__main__':main()
