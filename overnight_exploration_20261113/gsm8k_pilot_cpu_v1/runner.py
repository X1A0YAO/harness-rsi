"""Inference-agnostic zero-update orchestration. No executable model backend."""
import json,math,os,time
from pathlib import Path
from protocol import CAPS,SLOTS,VERSION,Harness,JournalLedger,digest,freeze

class Engine:
    def __init__(self,out,registry,catalog,codec,renderer,backend,limits=None,write_request=None,started_at=None):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False)
        self.registry=registry;self.catalog=catalog;self.codec=codec;self.renderer=renderer;self.backend=backend
        self.ledger=JournalLedger(self.out/'ledger.jsonl',registry,**(CAPS if limits is None else limits))
        self.cache={};self.stopped=False;self.selected=None;self.started=time.monotonic() if started_at is None else started_at;self.metrics=0
        self.write_request=write_request or self._request
        self.executor_identity={'base_revision':'70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
          'mode':backend.kind,'adapter':'none','decoder':'greedy','renderer':VERSION,'codec':codec.identity}
    def event(self,row):
        with (self.out/'events.jsonl').open('ab') as f:f.write(freeze(row)+b'\n');f.flush();os.fsync(f.fileno())
    def _request(self,row):
        with (self.out/'requests.jsonl').open('ab') as f:f.write(freeze(row)+b'\n');f.flush();os.fsync(f.fileno())
    def guard(self):
        if self.stopped:raise RuntimeError('Terminal engine; retry forbidden')
        if time.monotonic()-self.started>=1800:raise RuntimeError('Global pilot deadline')
    def generate(self,*,ids,role,phase,task_ids,maximum,metadata,episode=None,stage=None,stream=None):
        receipt=None
        try:
            self.guard()
            if role=='proposer':
                receipt=self.ledger.reserve_proposer(task_ids=list(task_ids),phase=phase,input_tokens=len(ids),max_output_tokens=maximum)
            else:receipt=self.ledger.reserve_executor(episode,stage,input_tokens=len(ids),max_output_tokens=maximum)
            request={'receipt':receipt,'role':role,'phase':phase,'task_ids':list(task_ids),'input_ids':list(ids),
              'max_new_tokens':maximum,'metadata':metadata,'stream_id':stream,
              'policy':{'sample':role=='proposer','temperature':1,'top_p':1,'top_k':0,
                'eos_id':self.codec.eos_id,'suppress_ids':sorted(self.codec.special_ids-{self.codec.eos_id})}}
            self.write_request(request)  # Durable actual inputs before the backend sees them.
            self.ledger.start(receipt)
            raw=self.backend.generate(freeze(request))  # Immutable copy, no gold or catalog object.
            generated=tuple(raw['generated_ids']);reason=raw['finish_reason'];logs=tuple(raw.get('logprobs',()))
            if not generated or len(generated)>maximum or raw['input_tokens']!=len(ids):raise ValueError('Measured token mismatch')
            if any(type(x) is not int or not self.codec.valid_id(x) for x in generated):raise ValueError('Unknown generated ID')
            if reason=='eos':
                if generated[-1]!=self.codec.eos_id or self.codec.eos_id in generated[:-1]:raise ValueError('EOS placement')
                kept=generated[:-1]
            elif reason=='length':
                if len(generated)!=maximum or self.codec.eos_id in generated:raise ValueError('Length termination mismatch')
                kept=generated
            else:raise ValueError('Unknown finish reason')
            if set(kept).intersection(self.codec.special_ids):raise ValueError('Suppressed/control ID produced')
            text=self.codec.decode(kept)
            if '\ufffd' in text or '\0' in text:raise ValueError('Invalid output decoding')
            if role=='proposer' and (len(logs)!=len(generated) or any(not math.isfinite(x) or x>0 for x in logs)):
                raise ValueError('Missing/nonfinite sequence score including terminal')
            result={'generated_ids':list(generated),'kept_ids':list(kept),'text':text,'finish_reason':reason,
              'raw_logprobs':list(logs),'sequence_logprob':sum(logs) if role=='proposer' else None}
            # Persist response BEFORE finalizing measured receipt; unknown usage stays reserved on write failure.
            self.event({'event':'generation_result','receipt':receipt,'result':result})
            self.ledger.complete(receipt,input_tokens=len(ids),output_tokens=len(generated))
            return result
        except BaseException as exc:
            self.stopped=True
            if receipt is not None and not self.ledger.poisoned and self.ledger.core.receipts[receipt]['status']=='started':
                self.ledger.fail(receipt,str(exc))
            raise
    def evaluate(self,task_id,harness,name,phase):
        self.guard();split=self.registry.split(task_id,phase)
        if phase=='query' and self.selected is None:raise PermissionError('Selection not sealed before query')
        task=self.catalog.public_task(task_id,phase)
        key=digest({'task':task,'split':split,'harness':harness.identity,'executor':self.executor_identity})
        hit=key in self.cache
        episode=self.ledger.episode(task_id=task_id,phase=phase,key=key,cache_hit=hit)
        if hit:final=dict(self.cache[key])
        else:
            draft=self.generate(ids=self.renderer.executor(task,harness,'draft'),role='executor',phase=phase,
              task_ids=(task_id,),maximum=512,metadata={'harness':name},episode=episode,stage='draft')
            final=self.generate(ids=self.renderer.executor(task,harness,'review',draft['kept_ids']),role='executor',phase=phase,
              task_ids=(task_id,),maximum=512,metadata={'harness':name},episode=episode,stage='review')
            self.cache[key]=dict(final)  # Generated strings/IDs only; no cached judgment.
        metric=self.catalog.score(task_id,final['text'],phase);self.metrics+=1
        value={'task_id':task_id,'harness':name,'phase':phase,'episode':episode,'cache_hit':hit,
          'final_ids':final['kept_ids'],'metric':metric}
        self.event({'event':'evaluation','value':value});return value
    def run(self):
        try:
            observations=[self.evaluate(k,self.renderer.parent,'parent','initial') for k in self.registry.support]
            shared=self.renderer.shared(self.registry,self.catalog,observations)
            # Both immutable requests for both candidates are prepared before any sampling.
            requests=tuple((candidate,name,self.renderer.proposer(shared,name),digest([42,candidate,name,digest(json.loads(shared))]))
              for candidate in range(2) for name in SLOTS)
            children=[{},{}];valid=0;sampling=[]
            for candidate,name,ids,stream in requests:
                result=self.generate(ids=ids,role='proposer',phase='initial',task_ids=self.registry.support,maximum=64,
                  metadata={'candidate':candidate,'slot':name,'shared_context_hash':digest(json.loads(shared))},stream=stream)
                canonical,good=self.renderer.valid_slot(result['text']);valid+=good
                effective=canonical if good else self.renderer.parent.slot(name)
                children[candidate][name]=effective
                row={'candidate':candidate,'slot':name,'valid':good,'effective_ids':list(effective),'original':result,'stream_id':stream}
                sampling.append(row);self.event({'event':'slot_mapping','value':row})
            if valid<2:raise RuntimeError('Fewer than2of4 valid slot generations; no further inference')
            harnesses={'parent':self.renderer.parent,'manual':self.renderer.manual,
              'candidate0':Harness(**children[0]),'candidate1':Harness(**children[1])}
            support={'parent':observations}
            for name in ('manual','candidate0','candidate1'):
                support[name]=[self.evaluate(k,harnesses[name],name,'initial') for k in self.registry.support]
            values={name:sum(x['metric']['numeric_correct'] for x in rows) for name,rows in support.items()}
            names=('parent','manual','candidate0','candidate1')
            winner=max(names,key=lambda name:(values[name],-names.index(name)))
            selected={'name':winner,'harness':harnesses[winner].identity,'support_counts':values}
            self.event({'event':'selection_sealed','value':selected})
            self.selected=selected  # Only after successful fsync; query is unavailable before this line.
            query={}
            for label,name in (('parent','parent'),('manual','manual'),('selected',winner)):
                query[label]=[self.evaluate(k,harnesses[name],name,'query') for k in self.registry.query]
            result={'status':'COMPLETE_ORCHESTRATION','selected':selected,'support':support,'query':query,
              'sampling':sampling,'metrics':self.metrics,'resources':self.ledger.core.summary(),'backend':self.backend.kind}
            self.event({'event':'terminal','value':result});self.stopped=True
            with (self.out/'summary.json').open('x') as f:json.dump(result,f,indent=2)
            return result
        except BaseException as exc:
            self.stopped=True
            self.event({'event':'terminal_failure','reason':str(exc),'resources':self.ledger.core.summary()})
            raise
