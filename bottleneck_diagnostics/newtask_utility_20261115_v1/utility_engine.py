"""Complete-pipeline factual evaluation and frozen support-only search."""
import json,time
from pathlib import Path
from utility_common import setup,dump,digest,freeze,H0,H1,CAPS
setup()
from probe_engine import Ledger as OldLedger,validate
from bottleneck_diagnostics.output_semantics_contract_v1.contracts import answer_value,operation_id
from utility_prompts import executor_ids,feedback,proposer_ids
class Ledger(OldLedger):
    def reserve(self,q):
        if q['receipt']!=len(self.requests) or len(self.requests)>=200:raise RuntimeError('200 ordered request cap')
        actor=q['role']=='proposer';stage=q['metadata']['stage']
        if q['max_new_tokens']!=(512 if stage=='draft' else 64) or actor!=(stage=='proposer'):raise RuntimeError('Role output cap')
        if sum(x['role']=='proposer' for x in self.requests.values())+actor>8 or sum(x['role']=='executor' for x in self.requests.values())+(not actor)>192:raise RuntimeError('Role request caps')
        if not 1<=len(q['input_ids'])<=2048 or sum(x['input_tokens'] for x in self.requests.values())+len(q['input_ids'])>409600:raise RuntimeError('Input cap')
        if sum(x['max_output_tokens'] for x in self.requests.values())+q['max_new_tokens']>55808:raise RuntimeError('Output reservation cap')
        value={'receipt':q['receipt'],'role':q['role'],'request_sha256':digest(q),'input_tokens':len(q['input_ids']),
          'max_output_tokens':q['max_new_tokens'],'status':'started','metadata':q['metadata']}
        self.append('reserve_before_backend',value);self.requests[q['receipt']]=value
def execute(data,templates,registry,backend,codec,catalog,out,deadline,resource=lambda:{'kind':'CPU_STUB'}):
    out=Path(out);out.mkdir(exist_ok=False);ledger=Ledger(out/'ledger.jsonl');requests=[];rows=[];pipelines=[];candidates=[];query_access=[]
    dump(out/'DATA_IDENTITY.json',{'data_sha256':digest(data),'templates_sha256':digest(templates)})
    policies={role:{'sample':role=='proposer','temperature':1,'top_p':1,'top_k':0,'eos_id':codec.eos_id,'suppress_ids':sorted(codec.special_ids-{codec.eos_id})} for role in ('executor','proposer')}
    def call(role,phase,keys,ids,meta,stream=None):
        if time.monotonic()>=deadline:raise RuntimeError('Worker deadline')
        if phase=='query':
            sealed=(out/'selection.json').exists();query_access.append({'receipt':len(requests),'selection_on_disk_before_call':sealed})
            if not sealed:raise PermissionError('Query before selection')
        q={'receipt':len(requests),'role':role,'phase':phase,'task_ids':list(keys),'input_ids':ids,'max_new_tokens':512 if meta['stage']=='draft' else 64,
          'metadata':meta,'stream_id':stream,'policy':policies[role]}
        started=False
        try:
            for k in keys:registry.split(k,phase)
            ledger.reserve(q);started=True;requests.append(q);dump(out/f"request_{q['receipt']:03d}.json",q)
            began=time.time();result=validate(backend.generate(freeze(q)),q,codec)
            row={'receipt':q['receipt'],'metadata':meta,'phase':phase,'task_ids':list(keys),'result':result,'started_unix':began,'finished_unix':time.time(),'resource':resource()}
            if meta['stage']=='review':
                packet=answer_value(result['text'],role='EXECUTOR_VALUE');row['answer_interface']=packet;row['metric']=catalog.score(keys[0],packet['rendered'] if packet['accepted'] else '',phase)
            if role=='proposer':row['operation_interface']=operation_id(result['text'],slot=meta['slot'])
            dump(out/f"response_{q['receipt']:03d}.json",row);ledger.complete(q['receipt'],result);rows.append(row);return row
        except BaseException as exc:
            if started:ledger.fail(q['receipt'],repr(exc))
            dump(out/'terminal_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'completed_requests':len(rows),'ledger':ledger.summary()});raise
    def pipeline(key,config,ops,phase):
        if len(pipelines)>=96:raise RuntimeError('96 pipeline cap')
        common={'config':config,'task_id':key,'pipeline':len(pipelines)}
        draft=call('executor',phase,[key],executor_ids(templates,key,ops,'draft'),{**common,'stage':'draft'})
        review=call('executor',phase,[key],executor_ids(templates,key,ops,'review',draft['result']['kept_ids']),{**common,'stage':'review','draft_receipt':draft['receipt']})
        row={'pipeline':len(pipelines),'task_id':key,'config':config,'operations':ops,'phase':phase,'draft':draft,'review':review}
        dump(out/f"pipeline_{len(pipelines):03d}.json",row);pipelines.append(row);return row
    parents=[pipeline(k,'H0',H0,'initial') for k in registry.support]
    shared=feedback(codec,data,parents);shared_hash=digest(shared);dump(out/'SUPPORT_FEEDBACK_SEAL.json',{'feedback':shared,'sha256':shared_hash,'H0_only':True,'no_query':True})
    for i in range(4):
        slots={};proposals=[]
        for slot in ('draft_instruction','review_instruction'):
            ids=proposer_ids(codec,shared,slot);stream=digest({'protocol':'newtask_utility_20261115_v1','seed':42,'candidate':i,'slot':slot,'feedback_sha256':shared_hash})
            r=call('proposer','initial',registry.support,ids,{'stage':'proposer','candidate':i,'slot':slot},stream);proposals.append(r)
            if r['operation_interface']['accepted']:slots[slot]=r['operation_interface']['operation']
        valid=len(slots)==2;c={'id':'C'+str(i),'index':i,'valid':valid,'operations':slots if valid else None,'proposal_receipts':[r['receipt'] for r in proposals],
          'nonBASE':valid and slots!=H0,'duplicate_of':[x['id'] for x in candidates if valid and x['valid'] and x['operations']==slots]}
        candidates.append(c)
    if digest(shared)!=shared_hash:raise RuntimeError('Feedback mutated')
    dump(out/'CANDIDATES.json',candidates)
    configurations=[('H1',H1)]+[(c['id'],c['operations']) for c in candidates if c['valid']]
    for index,key in enumerate(registry.support):
        order=configurations[index%len(configurations):]+configurations[:index%len(configurations)]
        for name,ops in order:pipeline(key,name,ops,'initial')
    valid=[c for c in candidates if c['valid']]
    scores={c['id']:sum(p['review']['metric']['numeric_correct'] for p in pipelines if p['config']==c['id'] and p['phase']=='initial') for c in valid}
    chosen=min(valid,key=lambda c:(-scores[c['id']],c['index'])) if valid else None
    selection={'selected':None if chosen is None else chosen['id'],'operations':None if chosen is None else chosen['operations'],
      'support_correct_counts':scores,'support_ids':list(registry.support),'sealed_before_query':True,'next_receipt':len(requests),
      'rule':'max support correct count then smallest preregistered candidate index; no positive-gain requirement',
      'support_pipeline_sha256':digest(pipelines),'all_invalid_no_H2':not valid}
    dump(out/'selection.json',selection);registry.enable_query(selection)
    configs=[('H0',H0),('H1',H1)]+([('H2',chosen['operations'])] if chosen else [])
    for index,key in enumerate(registry.query):
        order=configs[index%len(configs):]+configs[:index%len(configs)]
        for name,ops in order:pipeline(key,name,ops,'query')
    expected_pipes=48+8*len(valid)+(16 if valid else 0);expected_requests=2*expected_pipes+8
    if len(pipelines)!=expected_pipes or len(rows)!=expected_requests or len(requests)!=expected_requests:raise RuntimeError('Branch conservation')
    result={'requests':requests,'responses':rows,'pipelines':pipelines,'candidates':candidates,'selection':selection,'ledger':ledger.summary(),
      'CPU_task_scores':len(pipelines),'cache_hits':0,'backwards':0,'updates':0,'Proposer_requests':8,'Executor_requests':len(pipelines)*2,'pipeline_count':len(pipelines),
      'query_access_audit':query_access,'all_query_after_selection':all(x['selection_on_disk_before_call'] for x in query_access),'support_feedback_sha256':shared_hash}
    dump(out/'summary.json',result);return result
