"""Lossless archive and bounded multipart publication; never performs inference."""
import ast,hashlib,json,os,time,zipfile
from cover_common import B,ROOT,CAPS,read,sha,dump,verify
def main():
    impl=verify();a=read(B/'ANALYSIS.json');scope=read(B/'EXECUTION_SCOPE.json')
    if read(B/'postflight_processes.json')['other_python_workers'] or not read(B/'real_supervision/supervisor.json')['cleanup']['confirmed_no_live_owned']:raise RuntimeError('Cleanup gate')
    state={'status':'COMPLETE_WAIT_USER_REVIEW_NO_TRAINING','run_id':B.name,'initial_reservation':'RUN_STATE_INITIAL.json','caps':CAPS,
      'actual':{'Executor_requests':72,'Proposer_requests':0,'pipelines':36,'model_loads':1,'output_tokens':a['worker']['output_tokens'],
      'input_tokens':a['worker']['input_tokens'],'root_forward_attempts':a['worker']['root_forward_attempts'],'root_fed_tokens':a['worker']['root_fed_tokens'],
      'model_wall_seconds':a['exit']['global_elapsed_seconds'],'backwards':0,'updates':0,'paid_API_calls':0,'model_retries':0},
      'mathematics':{k:v for k,v in a['mathematics'].items() if k not in ('effects',)},'B_GPU_check_executed':False,'formal_training_started':False,
      'cleanup_confirmed':True,'finished_unix':a['exit']['completed_unix'],'report_sha256':sha(B/'REPORT.md')}
    dump(B/'FINAL_RUN_STATE.json',state)
    with (B/'WORK_LOG.md').open('a',encoding='utf-8') as f:f.write('\n## 完成/停止\n\n'+json.dumps(state['actual'],ensure_ascii=False)+'\n\n完整网格、条件效应/交互及H2差距分解已保存；没有Proposer/反向/更新或B线GPU检查。模型清理确认，不使用余额补跑。\n')
    paths=sorted(p for p in B.rglob('*') if p.is_file() and p.name not in ('package.log','COMPLETE_EXECUTION_LOGS.zip','EXECUTION_ARCHIVE.json','SYNC_RECEIPT.json'))
    for p in paths:
        if p.suffix=='.py':ast.parse(p.read_text())
        if p.suffix in ('.pt','.safetensors','.npy','.bin'):raise RuntimeError('No model/gradient weights in archive')
    members={str(p.relative_to(B)):sha(p) for p in paths};dest=B/'COMPLETE_EXECUTION_LOGS.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(dest) as z:
        if z.testzip() is not None or {n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}!=members:raise RuntimeError('Lossless zip verification')
    dump(B/'EXECUTION_ARCHIVE.json',{'archive':dest.name,'bytes':dest.stat().st_size,'sha256':sha(dest),'members':members,
      'lossless_members_verified':True,'source_pins_unchanged':len(impl['source_sha256']),'model_weights_uploaded':False})
    # Known connector transport limits: publish small pieces rather than retry a large blob.
    parts=[];offset=0;part_dir=B/'archive_parts';part_dir.mkdir(exist_ok=False)
    with dest.open('rb') as f:
        while True:
            raw=f.read(262144)
            if not raw:break
            name='COMPLETE_EXECUTION_LOGS.zip.part'+str(len(parts)).zfill(3);p=part_dir/name
            with p.open('xb') as out:out.write(raw)
            parts.append({'file':'archive_parts/'+name,'offset':offset,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()});offset+=len(raw)
    h=hashlib.sha256()
    for p in parts:
        raw=(B/p['file']).read_bytes()
        if len(raw)!=p['bytes'] or hashlib.sha256(raw).hexdigest()!=p['sha256']:raise RuntimeError('Publication piece')
        h.update(raw)
    if offset!=dest.stat().st_size or h.hexdigest()!=sha(dest):raise RuntimeError('Reassembly verification')
    dump(B/'MULTIPART_ARCHIVE.json',{'reason':'Use bounded pieces for GitHub connector; no failed model or publication retry','original_file':dest.name,
      'original_bytes':offset,'original_sha256':sha(dest),'parts':parts,'reassembled_sha256_verified':True})
    if sum(p.stat().st_size for p in B.rglob('*') if p.is_file())>CAPS['artifact_bytes']:raise RuntimeError('Total256MiB artifact cap')
    print({'status':'LOSSLESS_ARCHIVE_AND_PARTS_VERIFIED','members':len(members),'zip_bytes':offset,'parts':len(parts),'model_calls_added':0},flush=True)
if __name__=='__main__':main()
