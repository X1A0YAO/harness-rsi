"""Post-run recount only; strict numeric interface, no new scoring or model calls."""
import hashlib,json,time
from pathlib import Path
from numeric_common import B,N,OLD,read,sha,digest,dump,verify
def main():
    impl=verify();exit_info=read(B/'REAL_EXIT.json');worker=read(B/'real_execution/worker_summary.json');controller=read(B/'real_supervision/controller_summary.json')
    if exit_info['status']!='COMPLETE' or controller['status']!='COMPLETE':raise RuntimeError('Not complete; retain failed usage')
    q=read(B/'real_execution/prepared_requests.json');records=[read(B/f'real_execution/flow/response_{i:02d}.json') for i in range(8)]
    if q!=read(B/'PREPARED_REQUESTS.json') or len(records)!=worker['high_level_requests']:raise RuntimeError('Input/receipt mismatch')
    if sum(len(r['result']['generated_ids']) for r in records)!=worker['output_tokens'] or worker['root_forward_attempts']!=worker['output_tokens']:raise RuntimeError('Token conservation')
    if worker['input_tokens']+worker['output_tokens']-8!=worker['root_fed_tokens']:raise RuntimeError('Fed conservation')
    cells={}
    for condition in ('S0','S1'):
        group=[r for r in records if r['metadata']['condition']==condition]
        cells[condition]={'requests':len(group),'accepted':sum(r['answer_interface']['accepted'] for r in group),
          'correct':sum(r['metric']['numeric_correct'] for r in group),'EOS':sum(r['result']['finish_reason']=='eos' for r in group),
          'length':sum(r['result']['finish_reason']=='length' for r in group),'output_tokens':sum(len(r['result']['generated_ids']) for r in group),
          'raw':[{'receipt':r['receipt'],'block':r['metadata']['block'],'text':r['result']['text'],'strict':r['answer_interface'],'metric':r['metric']} for r in group]}
    rep=[]
    for r in records:
        if r['metadata']['condition']=='S0':
            old=read(N/f"probe2_numeric_fewshot_v1/real_execution/flow/response_{r['metadata']['historical_receipt']:02d}.json")
            same=r['result']['generated_ids']==old['result']['generated_ids']
            if not same:raise RuntimeError('S0 greedy generated-ID replication failed')
            rep.append({'receipt':r['receipt'],'historical_receipt':r['metadata']['historical_receipt'],'exact_IDs':same})
    pairs=[]
    for block in range(4):
        a=next(r for r in records if r['metadata']['block']==block and r['metadata']['condition']=='S0')
        b=next(r for r in records if r['metadata']['block']==block and r['metadata']['condition']=='S1')
        pairs.append({'block':block,'rescue':not a['answer_interface']['accepted'] and b['answer_interface']['accepted'],
          'regression':a['answer_interface']['accepted'] and not b['answer_interface']['accepted']})
    samples=[read(B/'real_supervision/admission.json'),read(B/'real_supervision/final_memory.json')]
    samples.extend(json.loads(s)['snapshot'] for s in (B/'real_supervision/telemetry.jsonl').read_text().splitlines())
    result={'status':'PASS_SAVED_PROBE_ACCOUNTING_GATE_NOT_MET','cells':cells,'paired':pairs,'control_replication':rep,
      'treatment_gate_pass':cells['S1']['accepted']==cells['S1']['correct']==4,'worker':worker,'exit':exit_info,'controller':controller,
      'min_observed_headroom_gib':min(s['headroom_gib'] for s in samples),'host_samples':len(samples),
      'post_analysis_model_tokenizer_task_score_updates':0,'interpretation':'Partial format rescue; no cap increase or parser relaxation justified by EOS-invalid cases'}
    dump(B/'ANALYSIS.json',result)
    print({'status':result['status'],'cells':{k:{a:v[a] for a in ('accepted','correct','EOS','length','output_tokens')} for k,v in cells.items()},
      'treatment_gate':result['treatment_gate_pass'],'control_ID_replications':len(rep)},flush=True)
if __name__=='__main__':main()
