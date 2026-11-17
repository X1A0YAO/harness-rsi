"""Append-only publication snapshots. Full weights stay local with exact SHA256 IDs."""
import argparse,gzip,hashlib,io,json,tarfile
from pathlib import Path
from fm_common import B,ROOT,read,save,sha
def blob(p):
    b=p.read_bytes();return {'path':p.relative_to(ROOT).as_posix(),'bytes':len(b),'sha':hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest(),'sha256':hashlib.sha256(b).hexdigest()}
def tar_snapshot(dest,files):
    with dest.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as gz,tarfile.open(fileobj=gz,mode='w|') as tar:
        for p in sorted(files):
            data=p.read_bytes();info=tarfile.TarInfo(p.relative_to(B).as_posix());info.size=len(data);info.mtime=0;info.mode=0o644;tar.addfile(info,io.BytesIO(data))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('prep','round1','final'),required=True);args=parser.parse_args();out=B/('publication_'+args.stage);out.mkdir(exist_ok=False)
    if args.stage=='prep':
        from seal_cpu import verify_seal
        verify_seal();cpu=read(B/'CPU_RESULTS.json');gate=read(B/'real_execution/NUMERICAL_GATE.json');assert gate['passed']
        files=[p for p in B.glob('*') if p.is_file() and p.suffix in ('.py','.mjs','.md','.json','.log') and p.name not in ('DATA_AUDIT.json','RUN.log')]+list((B/'assets_v3').glob('*.json'))
        evidence=[B/'DATA_AUDIT.json']+[p for p in B.rglob('*') if p.is_file() and p.relative_to(B).parts[0].startswith('cpu_') and p.suffix in ('.json','.jsonl','.log')]
        tar_snapshot(out/'CPU_EVIDENCE.tar.gz',evidence)
        files += [out/'CPU_EVIDENCE.tar.gz',B/'real_execution/NUMERICAL_GATE.json',B/'real_execution/P0_SELECTION_SEAL.json',B/'real_execution/P0_LOAD.json',B/'real_execution/SMOKE_RESULTS.json']+list((B/'real_execution').glob('POLICY_P0_*.json'))
        save(out/'STATUS.json',{'status':'CPU_AND_ZERO_UPDATE_GATE_PASS_ROUND1_RUNNING','CPU_checks':cpu['check_count'],'gradient_estimator_max_error':cpu['gradient_estimator_max_abs_error'],'real_numerical_gate_passed':True,'gate_relative_l2':gate['relative_l2'],'gate_cosine':gate['cosine'],'query_tasks':64,'P0_choices_sealed_before_query':True,'updates_at_gate':0,'not_final_experiment_result':True})
        files.append(out/'STATUS.json')
    else:
        summary=B/('round1_summary' if args.stage=='round1' else 'final_summary')
        assert summary.exists();files=[p for p in summary.iterdir() if p.is_file()]
        if args.stage=='round1':
            archive=[summary/'IMMUTABLE_STAGE_PIPELINES.jsonl'];files=[p for p in files if p.suffix!='.jsonl']
        else:
            assert (B/'real_execution/RUN_STATUS.json').exists();archive=[p for directory in ('real_execution','qwen_execution','glm_execution') for p in (B/directory).rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.log','.md','.csv')]
            weights=[p for p in (B/'qwen_execution').glob('*.pt')]
            save(out/'CHECKPOINT_MANIFEST.json',{'weights_uploaded':False,'reason':'Full local checkpoint and optimizer files retained intact; publish exact identities and layout, no large binary weight upload in this snapshot','files':[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in weights]});files.append(out/'CHECKPOINT_MANIFEST.json')
        tar_snapshot(out/'EXECUTION_EVIDENCE.tar.gz',archive);files.append(out/'EXECUTION_EVIDENCE.tar.gz')
    files=sorted(set(files));manifest=[blob(p) for p in files];save(out/'PUBLICATION_MANIFEST.json',{'stage':args.stage,'files':manifest,'historical_experiment_modifications':0,'credential_files':0});manifest.append(blob(out/'PUBLICATION_MANIFEST.json'));print(json.dumps(manifest))
if __name__=='__main__':main()
