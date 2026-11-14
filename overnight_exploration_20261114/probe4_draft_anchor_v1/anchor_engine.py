"""Prespecified A gate then optional support/query; no retries or parser fallback."""
import json,time
from pathlib import Path
from anchor_common import setup,dump,freeze,digest,read,PREVIOUS
setup()
from probe_engine import Ledger as OriginalLedger,validate
from bottleneck_diagnostics.output_semantics_contract_v1.contracts import answer_value
class Ledger(OriginalLedger):
    def reserve(self,q):
        if q['receipt']!=len(self.requests) or len(self.requests)>=32:raise RuntimeError('32 ordered request cap')
        if q['max_new_tokens'] not in (64,512):raise RuntimeError('Output stage cap')
        if sum(x['input_tokens'] for x in self.requests.values())+len(q['input_ids'])>65536:raise RuntimeError('Input cap')
        if sum(x['max_output_tokens'] for x in self.requests.values())+q['max_new_tokens']>5632:raise RuntimeError('Output reservation cap')
        value={'receipt':q['receipt'],'request_sha256':digest(q),'input_tokens':len(q['input_ids']),
          'max_output_tokens':q['max_new_tokens'],'status':'started','metadata':q['metadata']}
        self.append('reserve_before_backend',value);self.requests[q['receipt']]=value
def execute(stage_a,templates,registry,backend,codec,catalog,out,deadline,resource=lambda:{'kind':'CPU_FIXTURE'}):
    out=Path(out);out.mkdir(exist_ok=False);ledger=Ledger(out/'ledger.jsonl');responses=[];requests=[];query_checks=[]
    seal=digest(stage_a);dump(out/'stage_A_before_inference.json',stage_a);dump(out/'stage_B_templates_before_inference.json',templates)
    def call(q):
        started=False
        try:
            if time.monotonic()>=deadline:raise RuntimeError('Probe deadline')
            registry.split(q['task_ids'][0],q['phase'])
            if q['phase']=='query':
                allowed=(out/'selection.json').exists();query_checks.append({'receipt':q['receipt'],'selection_exists_before_backend':allowed})
                if not allowed:raise PermissionError('No query model call before sealed support selection')
            ledger.reserve(q);started=True;requests.append(q);dump(out/f"request_{q['receipt']:02d}.json",q)
            began=time.time();result=validate(backend.generate(freeze(q)),q,codec)
            row={'receipt':q['receipt'],'task_id':q['task_ids'][0],'phase':q['phase'],'metadata':q['metadata'],
              'result':result,'started_unix':began,'finished_unix':time.time(),'resource':resource()}
            if q['metadata']['kind']!='new_draft':
                packet=answer_value(result['text'],role='EXECUTOR_VALUE');row['answer_interface']=packet
                row['metric']=catalog.score(q['task_ids'][0],packet['rendered'] if packet['accepted'] else '',q['phase'])
            dump(out/f"response_{q['receipt']:02d}.json",row);ledger.complete(q['receipt'],result);responses.append(row);return row
        except BaseException as exc:
            if started:ledger.fail(q['receipt'],repr(exc))
            dump(out/'terminal_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'completed_requests':len(responses),
              'max_requests_not_started':32-len(ledger.requests),'ledger':ledger.summary()});raise
    for q in stage_a:call(q)
    if digest(stage_a)!=seal:raise RuntimeError('StageA seal changed')
    rep=[]
    for row in responses:
        if row['metadata']['condition']=='PRESENT':
            old=read(PREVIOUS/f"real_execution/flow/response_{row['metadata']['historical_receipt']:02d}.json")
            same=row['result']['generated_ids']==old['result']['generated_ids']
            if not same:raise RuntimeError('PRESENT generated-ID control replication failed')
            rep.append({'receipt':row['receipt'],'historical_receipt':row['metadata']['historical_receipt'],'exact_generated_IDs':same})
    empty=[r for r in responses if r['metadata']['condition']=='EMPTY']
    gate=len(empty)==4 and all(r['answer_interface']['accepted'] and r['metric']['numeric_correct'] for r in empty)
    dump(out/'STAGE_A_GATE.json',{'EMPTY_joint_gate_pass':gate,'strict':sum(r['answer_interface']['accepted'] for r in empty),
      'correct':sum(r['metric']['numeric_correct'] for r in empty),'denominator':4,'control_replication':rep,'no_threshold_change':True})
    def q_for(t,kind,ids,condition=None):
        return {'receipt':len(requests),'role':'executor','phase':t['phase'],'task_ids':[t['task_id']],
          'input_ids':ids,'max_new_tokens':512 if kind=='new_draft' else 64,'stream_id':None,'policy':t['policy'],
          'metadata':{'kind':kind,'condition':condition,'new_index':t['index'],'task_id':t['task_id']}}
    def evaluate(t):
        draft=call(q_for(t,'new_draft',t['draft_input_ids']))
        values=draft['result']['kept_ids']
        for condition in (('PRESENT','EMPTY') if t['index']%2==0 else ('EMPTY','PRESENT')):
            ids=t['review_prefix_ids']+(values if condition=='PRESENT' else [])+t['review_suffix_ids']
            if not 1<=len(ids)<=2048:raise RuntimeError('Actual review input cap; no resizing')
            call(q_for(t,'new_review',ids,condition))
    selection=None
    if gate:
        for t in templates:
            if t['phase']=='initial':evaluate(t)
        support=[r for r in responses if r['metadata']['kind']=='new_review' and r['phase']=='initial']
        counts={c:sum(r['metric']['numeric_correct'] for r in support if r['metadata']['condition']==c) for c in ('PRESENT','EMPTY')}
        selected='EMPTY' if counts['EMPTY']>counts['PRESENT'] else 'PRESENT'
        selection={'selected':selected,'support_correct_counts':counts,'support_task_ids':list(registry.new_support),
          'policy':'strict correct count; ties retain PRESENT parent','sealed_before_query':True,'next_receipt':len(requests),
          'support_receipts_sha256':digest(support)}
        dump(out/'selection.json',selection)
        for t in templates:
            if t['phase']=='query':evaluate(t)
    expected=32 if gate else 8
    if len(requests)!=expected or len(responses)!=expected:raise RuntimeError('Conditional request conservation')
    dump(out/'QUERY_ACCESS_AUDIT.json',{'checks':query_checks,'all_selection_before_query':all(x['selection_exists_before_backend'] for x in query_checks),
      'query_model_calls':len(query_checks),'stage_B_executed':gate})
    summary={'responses':responses,'requests':requests,'ledger':ledger.summary(),'stage_A_gate_pass':gate,'stage_B_executed':gate,
      'selection':selection,'CPU_task_scores':sum('metric' in r for r in responses),'Proposer_requests':0,'backwards':0,'updates':0,
      'stage_A_inputs_sha256':seal,'control_replication':rep,'cache_hits':0,'candidate_executions':0}
    dump(out/'summary.json',summary);return summary
