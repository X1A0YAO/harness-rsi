"""Deterministic mock graph and cache identities only. No inference or scoring."""
import hashlib,json,sys
from pathlib import Path
B=Path(__file__).resolve().parent
old=B.parent/'contract_v2'
proof=json.loads((old/'RESULTS.json').read_text())
assert hashlib.sha256((old/'journal.py').read_bytes()).hexdigest()==proof['source_sha256']['journal.py']
sys.path.insert(0,str(old))
from journal import Registry,Harness
from core import cache_key,fingerprint

class Graph:
    POLICIES=('none','episode_phase','episode_semantic','stage_semantic')
    def __init__(self,policy,registry,task_id,identity,trace,trial_id,global_counter):
        if policy not in self.POLICIES:raise ValueError('Unknown cache policy')
        if identity['adapter_state']!='disabled':raise ValueError('Executor adapter must be disabled')
        self.policy=policy;self.registry=registry;self.task_id=task_id
        self.task_text='HANDWRITTEN MOCK TASK FOR CACHE ACCOUNTING ONLY'
        self.identity=identity;self.trace=trace;self.trial_id=trial_id;self.global_counter=global_counter
        self.episodes={};self.stages={};self.calls=0;self.logical=0;self.episode_hits=0;self.stage_hits=0
        self.stage_counts={'draft':0,'review':0};self.workflow='draft-review-independent-slots-v1'
        self.verifier_revision='fixture-identity-only-no-checker'
    def payload(self,stage,harness,nonce,draft,split):
        p={'task_id':self.task_id,'task_hash':hashlib.sha256(self.task_text.encode()).hexdigest(),
           'split':split,'stage':stage,'nonce':nonce,'executor':self.identity,'workflow':self.workflow}
        if stage=='draft':p['instruction']=harness.draft_instruction
        elif stage=='review':p.update(instruction=harness.review_instruction,draft_response=draft)
        else:raise ValueError('Unknown stage')
        return p
    def call(self,payload):
        self.calls+=1;self.stage_counts[payload['stage']]+=1;self.global_counter[0]+=1
        if self.global_counter[0]>36864:raise RuntimeError('Mock call cap')
        key=fingerprint(payload);output=payload['stage']+':'+key
        self.trace.write(json.dumps({'trial':self.trial_id,'event':'mock_backend_call','stage':payload['stage'],
          'nonce':payload['nonce'],'request_sha256':key,'output_sha256':hashlib.sha256(output.encode()).hexdigest()})+'\n')
        return output
    def generation(self,payload):
        key=fingerprint(payload)
        if self.policy=='stage_semantic' and key in self.stages:
            self.stage_hits+=1;return self.stages[key]
        value=self.call(payload)
        if self.policy=='stage_semantic':self.stages[key]=value
        return value
    def evaluate(self,harness,phase,nonce):
        # Authorization occurs before either kind of cache lookup.
        split=self.registry.split(self.task_id,phase);self.logical+=1
        identity={**self.identity,'decoding':{**self.identity['decoding'],'evaluation_nonce':nonce}}
        ek=cache_key(harness,self.task_id,hashlib.sha256(self.task_text.encode()).hexdigest(),split,phase,identity,self.verifier_revision)
        if self.policy=='episode_semantic':
            ek=fingerprint({'task_id':self.task_id,'task_hash':hashlib.sha256(self.task_text.encode()).hexdigest(),
              'split':split,'harness':harness.__dict__,'executor':identity,'verifier':self.verifier_revision,'workflow':self.workflow})
        if self.policy in ('episode_phase','episode_semantic') and ek in self.episodes:
            self.episode_hits+=1;return self.episodes[ek]
        draft=self.generation(self.payload('draft',harness,nonce,None,split))
        final=self.generation(self.payload('review',harness,nonce,draft,split))
        if self.policy in ('episode_phase','episode_semantic'):self.episodes[ek]=final
        return final
