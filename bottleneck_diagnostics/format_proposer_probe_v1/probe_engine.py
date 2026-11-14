"""Write-ahead request ledger; empty/duplicate proposals remain observations."""
import json,math,os,time
from pathlib import Path
from probe_common import digest,freeze,dump

class Ledger:
    def __init__(self,path):self.path=Path(path);self.previous='0'*64;self.sequence=0;self.requests={};self.poisoned=False
    def append(self,op,value):
        if self.poisoned:raise RuntimeError('Poisoned ledger')
        row={'sequence':self.sequence,'previous':self.previous,'operation':op,'value':value}
        row['hash']=digest(row)
        try:
            with self.path.open('ab') as f:f.write(freeze(row)+b'\n');f.flush();os.fsync(f.fileno())
        except BaseException:self.poisoned=True;raise
        self.sequence+=1;self.previous=row['hash']
    def reserve(self,q):
        if q['receipt']!=len(self.requests) or len(self.requests)>=16:raise RuntimeError('Request count/order cap')
        if sum(x['input_tokens'] for x in self.requests.values())+len(q['input_ids'])>32768:raise RuntimeError('Input cap')
        if sum(x['max_output_tokens'] for x in self.requests.values())+q['max_new_tokens']>4608:raise RuntimeError('Output reservation cap')
        value={'receipt':q['receipt'],'request_sha256':digest(q),'input_tokens':len(q['input_ids']),
          'max_output_tokens':q['max_new_tokens'],'status':'started','metadata':q['metadata']}
        self.append('reserve_before_backend',value);self.requests[q['receipt']]=value
    def complete(self,receipt,result):
        r=self.requests[receipt]
        if r['status']!='started' or len(result['generated_ids'])>r['max_output_tokens']:raise RuntimeError('Receipt conservation')
        self.append('complete',{'receipt':receipt,'output_tokens':len(result['generated_ids']),'result_sha256':digest(result)})
        r.update(status='complete',output_tokens=len(result['generated_ids']))
    def fail(self,receipt,error):
        if not self.poisoned:self.append('fail_unknown_usage_stays_reserved',{'receipt':receipt,'error':str(error)})
        self.requests[receipt]['status']='failed'
    def summary(self):return {'requests':self.requests,'records':self.sequence,'last_hash':self.previous,
      'input_tokens':sum(x['input_tokens'] for x in self.requests.values()),
      'reserved_output_tokens':sum(x['max_output_tokens'] for x in self.requests.values()),
      'known_completed_output_tokens':sum(x.get('output_tokens',0) for x in self.requests.values())}

def validate(raw,q,codec):
    generated=list(raw['generated_ids']);reason=raw['finish_reason'];logs=list(raw.get('logprobs',[]))
    if not generated or len(generated)>q['max_new_tokens'] or raw['input_tokens']!=len(q['input_ids']):raise ValueError('Measured resource mismatch')
    if any(type(x) is not int or not codec.valid_id(x) for x in generated):raise ValueError('Generated IDs')
    if reason=='eos':
        if generated[-1]!=codec.eos_id or codec.eos_id in generated[:-1]:raise ValueError('EOS placement')
        kept=generated[:-1]
    elif reason=='length':
        if len(generated)!=q['max_new_tokens'] or codec.eos_id in generated:raise ValueError('Length termination')
        kept=generated
    else:raise ValueError('Finish reason')
    if set(kept).intersection(codec.special_ids):raise ValueError('Control ID produced')
    text=codec.decode(kept)
    if '\ufffd' in text or '\0' in text:raise ValueError('Invalid UTF8/NUL')
    actor=q['role']=='proposer'
    if actor and (len(logs)!=len(generated) or any(not math.isfinite(x) or x>0 for x in logs)):raise ValueError('Actor sequence probabilities')
    return {'generated_ids':generated,'kept_ids':kept,'text':text,'finish_reason':reason,
      'raw_logprobs':logs,'sequence_logprob':sum(logs) if actor else None}

def run_engine(planned,backend,codec,catalog,renderer,out,deadline,resource_sample=lambda:{'kind':'CPU_FIXTURE'}):
    out=Path(out);out.mkdir(exist_ok=False);ledger=Ledger(out/'ledger.jsonl');answers=[]
    immutable=tuple(freeze(q) for q in planned);actor_before=digest([json.loads(x) for x in immutable[8:]])
    dump(out/'all_requests_before_inference.json',[json.loads(x) for x in immutable])
    for encoded in immutable:
        q=json.loads(encoded);reserved=False
        try:
            if time.monotonic()>=deadline:raise RuntimeError('Worker global deadline')
            ledger.reserve(q);reserved=True;started=time.time()
            result=validate(backend.generate(encoded),q,codec)
            value={'receipt':q['receipt'],'metadata':q['metadata'],'result':result,'started_unix':started,'finished_unix':time.time(),
              'resource':resource_sample()}
            if q['role']=='executor':value['metric']=catalog.score(q['task_ids'][0],result['text'],'initial')
            else:
                canonical,valid=renderer.valid_slot(result['text'])
                value.update(formal_slot_valid=bool(valid),canonical_ids=list(canonical))
            # Keep result durable before changing receipt status.
            dump(out/(f"response_{q['receipt']:02d}.json"),value)
            ledger.complete(q['receipt'],result);answers.append(value)
        except BaseException as exc:
            if reserved:ledger.fail(q['receipt'],repr(exc))
            dump(out/'terminal_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'ledger':ledger.summary(),
              'completed_requests':len(answers),'next_requests_not_started':16-len(ledger.requests)})
            raise
    if digest([json.loads(x) for x in immutable[8:]])!=actor_before:raise RuntimeError('Proposer context mutated')
    result={'responses':answers,'ledger':ledger.summary(),'prepared_B_sha256_before_and_after':actor_before,
      'CPU_metric_evaluations':sum('metric' in x for x in answers),'cache_hits':0}
    dump(out/'summary.json',result);return result
