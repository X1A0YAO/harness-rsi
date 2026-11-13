"""Read-only saved trace audit/archival. No tokenizer, torch or worker execution."""
import hashlib,json,math,sys,zipfile
from pathlib import Path
from common import B,ROOT,sha,digest,dump
def main():
    prepared=json.loads((B/'PREPARED.json').read_text());result=json.loads((B/'RESULTS.json').read_text())
    assert all(sha(ROOT/p)==v for p,v in prepared['source_sha256'].items())
    assert all(sha(B/p)==v for p,v in prepared['manifest_sha256'].items())
    sys.path.insert(0,str(B.parent/'gsm8k_pilot_cpu_v1'))
    from protocol import Registry,read_journal
    registry=Registry();out=B/'cpu_execution'
    journal=read_journal(out/'flow/ledger.jsonl',registry)
    trace=[json.loads(line) for line in (out/'backend_trace.jsonl').read_text().splitlines()]
    requests=[json.loads(line) for line in (out/'flow/requests.jsonl').read_text().splitlines()]
    events=[json.loads(line) for line in (out/'flow/events.jsonl').read_text().splitlines()]
    roots=[x for x in trace if x['event']=='root_forward_attempt']
    begin=[x for x in trace if x['event']=='begin'];tokens=[x for x in trace if x['event']=='token']
    ends=[x for x in trace if x['event']=='end'];replays=[x['value'] for x in trace if x['event']=='replay_complete']
    assert len(requests)==len(begin)==len(ends)==52 and len(tokens)==626 and len(roots)==630
    assert [x['attempt'] for x in roots]==list(range(1,631))
    assert sum(x['replay'] for x in roots)==4 and len(replays)==4
    for request in requests:
        receipt=request['receipt'];saved=journal['state']['receipts'][str(receipt)]
        bs=[x for x in begin if x['receipt']==receipt];ts=[x for x in tokens if x['receipt']==receipt]
        es=[x for x in ends if x['receipt']==receipt]
        assert len(bs)==len(es)==1 and bs[0]['prompt_tokens']==len(request['input_ids'])
        assert saved['status']=='complete' and saved['measured_output']==len(ts)
        assert es[0]['generated_tokens']==len(ts) and [x['step'] for x in ts]==list(range(len(ts)))
        assert all(math.isfinite(x['logprob']) and x['logprob']<=0 for x in ts)
        if request['role']=='proposer':
            replay=next(x for x in replays if x['receipt']==receipt)
            assert replay['generated_ids']==[x['token_id'] for x in ts]
            assert replay['sampled_logprobs']==[x['logprob'] for x in ts]
            assert replay['input_tokens']==len(request['input_ids'])+len(ts)-1
            assert replay['generated_ids'][-1]==151645 and replay['new_tokens']==0
            delta=[a-b for a,b in zip(replay['replayed_logprobs'],replay['sampled_logprobs'])]
            assert replay['max_abs_token_logprob_delta']==max(map(abs,delta))==0
    evaluations=[x['value'] for x in events if x['event']=='evaluation']
    assert len(evaluations)==28 and sum(x['cache_hit'] for x in evaluations)==4
    support={name:sum(x['metric']['numeric_correct'] for x in evaluations if x['phase']=='initial' and x['harness']==name)
      for name in ('parent','manual','candidate0','candidate1')}
    assert support=={'parent':0,'manual':0,'candidate0':4,'candidate1':4}
    assert result['worker']['selected']['name']=='candidate0'
    controller=json.loads((B/'cpu_supervision/controller_summary.json').read_text())
    supervisor=json.loads((B/'cpu_supervision/supervisor.json').read_text())
    assert controller['status']=='COMPLETE' and supervisor['cleanup']['confirmed_no_live_owned']
    archive=B/'CPU_COMPLETE_LOGS.zip';files=sorted([p for d in (B/'cpu_execution',B/'cpu_supervision',B/'attempts') for p in d.rglob('*') if p.is_file()])
    files += [B/n for n in ('cpu.log','exit_code','default_worker_denied.log','CPU_authority_cannot_launch_REAL.log','positive_CPU.log','controller_reentry_denied.log')]
    members={str(p.relative_to(B)):sha(p) for p in files}
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:z.write(p,str(p.relative_to(B)))
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==set(members)
        assert all(hashlib.sha256(z.read(p)).hexdigest()==v for p,v in members.items())
    dump(B/'AUDIT.json',{'status':'PASS_SAVED_TRACE_AND_LOSSLESS_ARCHIVE_AUDIT','no_execution_repeated':True,
      'heavyweight_imports':0,'new_tokenizer_loads':0,'new_model_loads':0,'new_scoring_calls':0,
      'journal_records':journal['records'],'journal_last_hash':journal['last_hash'],'resource_charged':journal['state']['charged'],
      'generation_requests':52,'replays':4,'scripted_root_forwards':630,'logical_episodes':28,'cache_hits':4,
      'archive':archive.name,'archive_bytes':archive.stat().st_size,'archive_sha256':sha(archive),'member_sha256':members})
if __name__=='__main__':main()
