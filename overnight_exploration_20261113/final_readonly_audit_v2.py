"""Final files/process audit only. No tensor library, model, evaluator or experiment."""
import datetime,hashlib,json,os,sys,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def main():
    state=json.loads((B/'STATE.json').read_text());old=ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2'
    stop=json.loads((old/'STOP_AUDIT.json').read_text());summary=json.loads((old/'execution/summary.json').read_text())
    assert summary['status']=='STOP_NO_RETRY' and summary['completed_seeds']==[] and stop['counts']['updates']==16
    assert sha(old/'execution/summary.json')==state['original_summary_sha256']
    preserved=[];weight_metadata=[]
    suffixes=('.pt','.pth','.safetensors','.npy','.npz')
    for rel,h in stop['artifacts_sha256'].items():
        p=ROOT/rel
        if p.suffix.lower() in suffixes:
            weight_metadata.append({'path':rel,'exists':p.is_file(),'bytes_now':p.stat().st_size if p.exists() else None,'historical_sha256':h,'current_bytes_rehashed':False})
            assert p.is_file()
        else:
            assert sha(p)==h;preserved.append(rel)
    manifest_sizes=[]
    for line in (old/'execution/seed42/artifacts.jsonl').read_text().splitlines():
        x=json.loads(line);p=old/'execution'/x['path']
        assert p.is_file() and p.stat().st_size==x['bytes']
        manifest_sizes.append({'path':x['path'],'bytes':x['bytes'],'size_matches':True,'content_rehashed':False})
    adapters=sorted((ROOT/'bottleneck_diagnostics/runs/bottleneck_resume_seed42_v1_20261113').rglob('adapter_model.safetensors'))
    assert len(adapters)==4
    adapter_stat=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'content_rehashed':False} for p in adapters]
    scopes=[];source_count=0;member_count=0
    for name in ('frozen_pilot_ready_v1','budget_stopping_cpu_v1','sequence_credit_cpu_v1','residual_credit_cpu_v1','deletion_control_cpu_v1'):
        d=B/name;prepared=json.loads((d/'PREPARED.json').read_text());result=json.loads((d/'RESULTS.json').read_text());audit=json.loads((d/'AUDIT.json').read_text())
        assert result['status'].startswith('PASS') and audit['status'].startswith('PASS')
        for rel,h in prepared['source_sha256'].items():
            # Respect each producer's explicit manifest namespace. Root-level
            # files such as harness_rsi_4060_smoke.py need not contain a slash.
            p=d/rel if name in ('budget_stopping_cpu_v1','sequence_credit_cpu_v1') else ROOT/rel
            assert sha(p)==h;source_count+=1
        if 'archive' in audit:
            archive=d/audit['archive'];assert sha(archive)==audit['archive_sha256']
            with zipfile.ZipFile(archive) as z:
                assert set(z.namelist())==set(audit['member_sha256'])
                for rel,h in audit['member_sha256'].items():assert hashlib.sha256(z.read(rel)).hexdigest()==h;member_count+=1
        scopes.append({'scope':name,'result_status':result['status'],'saved_audit_status':audit['status'],
          'result_sha256':sha(d/'RESULTS.json'),'report_sha256':sha(d/'REPORT.md'),'archive_sha256':audit.get('archive_sha256')})
    auth=json.loads((B/'frozen_pilot_ready_v1/AUTHORIZATION_PENDING.json').read_text());assert auth['approved'] is False
    assert not (B/'frozen_pilot_ready_v1/gpu_execution').exists() and not (B/'frozen_pilot_ready_v1/gpu_supervision').exists()
    for k in ('GPU_probes','GPU_model_loads','GPU_seconds','training_updates','paid_API_calls'):assert state['consumed'][k]==0
    live=[];zombies=[];unread=[]
    entries=('worker.py','controller.py','launch.py','verify.py','analyze.py','run_load_probe.py','harness_rsi_4060_smoke.py')
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():continue
        try:
            args=[x.decode(errors='replace') for x in (p/'cmdline').read_bytes().split(b'\0') if x]
            if not any('/Proj/harness-rsi/' in x and x.endswith(entries) for x in args):continue
            fields=(p/'stat').read_text().rsplit(')',1)[1].split();item={'pid':int(p.name),'state':fields[0],'entry_files':[Path(x).name for x in args if x.endswith(entries)]}
            (zombies if fields[0]=='Z' else live).append(item)
        except (FileNotFoundError,ProcessLookupError):continue
        except PermissionError:unread.append(int(p.name))
    assert not live and not unread
    assert not any(k in sys.modules for k in ('torch','transformers','numpy','tokenizers'))
    output={'status':'PASS_FINAL_READONLY_FILES_AND_WSL_PROCESS_AUDIT','observed_at':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
      'original_status':summary['status'],'original_completed_updates':16,'original_complete_paired_seeds':0,
      'original_terminal_sha256':sha(old/'execution/summary.json'),'old_nonweight_files_rehashed':preserved,
      'old_tensor_files_metadata_only':weight_metadata,'old_manifest_size_checks':manifest_sizes,'positive_control_adapters_metadata_only':adapter_stat,
      'fresh_tensor_content_hashes':'Not recomputed. Historical hashes retained; presence/size only checked here.',
      'frozen_source_checks':source_count,'zip_member_hash_checks':member_count,'freshly_audited_scopes':scopes,
      'matching_live_WSL_project_workers':live,'matching_zombie_entries':zombies,'unreadable_processes':unread,
      'Windows_GPU_occupancy_and_memory':'Not queried; no fresh model admission claimed.',
      'REAL_proposal_approved':False,'REAL_scope_sha256':auth['scope_sha256'],
      'night_extra_model_loads_GPU_updates_paid_APIs':0,'model_tensor_library_imports':0,
      'limits':'This audit covers named files/scopes and WSL worker signatures; it does not prove all historical tensor contents or unrelated GPU idleness.'}
    output['prior_audit_failure']='FINAL_AUDIT_V1_FAILURE.json; file lookup corrected, no scientific experiment rerun'
    with (B/'FINAL_READONLY_AUDIT_V2.json').open('x') as f:json.dump(output,f,indent=2);f.flush();os.fsync(f.fileno())
    print(json.dumps({k:output[k] for k in ('status','observed_at','frozen_source_checks','zip_member_hash_checks','original_completed_updates','REAL_proposal_approved')}))
if __name__=='__main__':main()
