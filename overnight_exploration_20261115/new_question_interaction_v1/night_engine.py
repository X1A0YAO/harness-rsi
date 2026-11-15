"""Exactly32 freshly executed pipelines, Executor only, no cache/retry."""
import time
from pathlib import Path
from night_common import setup,read,dump,freeze,digest,CONFIGS
setup()
from probe_engine import Ledger as OriginalLedger,validate
from utility_prompts import executor_ids
from bottleneck_diagnostics.output_semantics_contract_v1.contracts import answer_value
class Ledger(OriginalLedger):
    def reserve(self,q):
        if q['receipt']!=len(self.requests) or len(self.requests)>=64:raise RuntimeError('64 ordered request cap')
        if q['role']!='executor' or q['phase']!='initial' or q['stream_id'] is not None or len(q['task_ids'])!=1:raise PermissionError('Executor development only')
        stage=q['metadata']['stage']
        if stage not in ('draft','review') or q['max_new_tokens']!=(512 if stage=='draft' else 64):raise RuntimeError('Stage output cap')
        if not 1<=len(q['input_ids'])<=2048 or sum(x['input_tokens'] for x in self.requests.values())+len(q['input_ids'])>131072:raise RuntimeError('Input cap')
        if sum(x['max_output_tokens'] for x in self.requests.values())+q['max_new_tokens']>18432:raise RuntimeError('Output reservation cap')
        v={'receipt':q['receipt'],'request_sha256':digest(q),'input_tokens':len(q['input_ids']),'max_output_tokens':q['max_new_tokens'],'status':'started','metadata':q['metadata']}
        self.append('reserve_before_backend',v);self.requests[q['receipt']]=v
def execute(schedule,templates,registry,backend,codec,catalog,out,deadline,resource=lambda:{'kind':'CPU_STUB'}):
    out=Path(out);out.mkdir(exist_ok=False);ledger=Ledger(out/'ledger.jsonl');requests=[];rows=[];pipelines=[];sealed=digest(schedule)
    if len(schedule)!=32:raise RuntimeError('32 scheduled pipelines required')
    expected={(key,c['id']) for key in registry.support for c in CONFIGS}
    if {(s['task_id'],s['configuration']['id']) for s in schedule}!=expected:raise RuntimeError('Complete8x4 schedule')
    dump(out/'schedule_before_inference.json',schedule);dump(out/'template_identity.json',{'sha256':digest(templates)})
    policy={'sample':False,'temperature':1,'top_p':1,'top_k':0,'eos_id':codec.eos_id,'suppress_ids':sorted(codec.special_ids-{codec.eos_id})}
    def call(ids,meta):
        q={'receipt':len(requests),'role':'executor','phase':'initial','task_ids':[meta['task_id']],'input_ids':ids,'max_new_tokens':512 if meta['stage']=='draft' else 64,'metadata':meta,'stream_id':None,'policy':policy}
        started=False
        try:
            if time.monotonic()>=deadline:raise RuntimeError('Worker deadline')
            registry.split(meta['task_id'],'initial');ledger.reserve(q);started=True;requests.append(q);dump(out/f"request_{q['receipt']:03d}.json",q)
            began=time.time();result=validate(backend.generate(freeze(q)),q,codec)
            row={'receipt':q['receipt'],'metadata':meta,'result':result,'started_unix':began,'finished_unix':time.time(),'resource':resource()}
            if meta['stage']=='review':
                packet=answer_value(result['text'],role='EXECUTOR_VALUE');row['answer_interface']=packet;row['metric']=catalog.score(meta['task_id'],packet['rendered'] if packet['accepted'] else '', 'initial')
            dump(out/f"response_{q['receipt']:03d}.json",row);ledger.complete(q['receipt'],result);rows.append(row);return row
        except BaseException as exc:
            if started:ledger.fail(q['receipt'],repr(exc))
            dump(out/'terminal_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'completed_requests':len(rows),'ledger':ledger.summary()});raise
    for s in schedule:
        c=s['configuration'];meta={'task_id':s['task_id'],'task_block':s['task_block'],'config':c['id'],'d':c['d'],'r':c['r'],'pipeline':s['pipeline']}
        if c!=CONFIGS[c['index']]:raise RuntimeError('Configuration changed')
        draft=call(executor_ids(templates,s['task_id'],c['operations'],'draft'),{**meta,'stage':'draft'})
        review=call(executor_ids(templates,s['task_id'],c['operations'],'review',draft['result']['kept_ids']),{**meta,'stage':'review','draft_receipt':draft['receipt']})
        row={**s,'draft':draft,'review':review};dump(out/f"pipeline_{s['pipeline']:03d}.json",row);pipelines.append(row)
    if len(rows)!=64 or len(pipelines)!=32 or digest(schedule)!=sealed:raise RuntimeError('Schedule/count conservation')
    result={'requests':requests,'responses':rows,'pipelines':pipelines,'ledger':ledger.summary(),'Executor_requests':64,'Proposer_requests':0,
      'CPU_task_scores':32,'cache_hits':0,'backwards':0,'updates':0,'schedule_sha256':sealed}
    dump(out/'summary.json',result);return result
