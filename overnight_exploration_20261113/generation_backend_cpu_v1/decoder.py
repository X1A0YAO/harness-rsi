"""Frozen-provider inference loop. No weight loading, HF generation or optimizer."""
import base64,hashlib,json,math,os,re,time
from pathlib import Path
import torch

VERSION='frozen-masked-local-generator-kv-v1'
def encode(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(value):return hashlib.sha256(encode(value)).hexdigest()
def state_hash(state):
    if state.dtype!=torch.uint8:raise ValueError('Expected RNG byte state')
    return hashlib.sha256(bytes(state.cpu().tolist())).hexdigest()
def state_base64(state):return base64.b64encode(bytes(state.cpu().tolist())).decode()

class Trace:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('xb'):pass
    def __call__(self,value):
        with self.path.open('ab') as f:f.write(encode(value)+b'\n');f.flush();os.fsync(f.fileno())

def masked_log_probs(logits,suppressed):
    if logits.ndim!=1 or not logits.numel():raise ValueError('One nonempty vocabulary vector required')
    values=logits.detach().to(dtype=torch.float32).clone()
    if len(set(suppressed))!=len(suppressed) or any(type(x) is not int or not 0<=x<len(values) for x in suppressed):raise ValueError('Mask IDs')
    allowed=torch.ones(len(values),dtype=torch.bool,device=values.device)
    if suppressed:
        ids=torch.tensor(suppressed,dtype=torch.long,device=values.device);values.index_fill_(0,ids,-math.inf);allowed[ids]=False
    if not bool(allowed.any()) or not bool(torch.isfinite(values[allowed]).all()):raise ValueError('Nonfinite/no allowed logits')
    return values-torch.logsumexp(values,dim=0),values

class TorchProvider:
    """Wrap an already-frozen callable; caller owns audited loading/admission."""
    def __init__(self,callable_model,device,identity):
        self.model=callable_model;self.device=torch.device(device);self.identity=identity
        if self.device.type not in ('cpu','cuda') or (self.device.type=='cuda' and self.device.index is None):raise ValueError('Explicit supported device required')
        if callable_model.training or any(p.requires_grad for p in callable_model.parameters()):raise ValueError('Provider must be eval and frozen')
        if hasattr(callable_model,'peft_config'):raise ValueError('Zero-training pilot permits no adapters')
        self.vocab_size=int(callable_model.config.vocab_size)
        self.forward_attempts=0
    def step(self,input_ids,past,processed):
        n=input_ids.shape[1]
        if past is not None and int(past.get_seq_length())!=processed:raise ValueError('Past length mismatch')
        positions=torch.arange(processed,processed+n,dtype=torch.long,device=self.device)
        self.forward_attempts+=1
        output=self.model(input_ids=input_ids,attention_mask=torch.ones((1,processed+n),dtype=torch.long,device=self.device),
          position_ids=positions.unsqueeze(0),cache_position=positions,past_key_values=past,
          use_cache=True,logits_to_keep=1,return_dict=True)
        if tuple(output.logits.shape)!=(1,1,self.vocab_size) or output.past_key_values is None:raise ValueError('Last-logit/KV output contract')
        if int(output.past_key_values.get_seq_length())!=processed+n:raise ValueError('Returned cache length mismatch')
        return output.logits[0,-1],output.past_key_values

class Backend:
    kind='LOCAL_FROZEN_PROVIDER_INFERENCE'
    def __init__(self,provider,registry,eos_id,suppressed_ids,valid_input_ids,trace,deadline,max_calls=60):
        self.provider=provider;self.registry=registry;self.eos=eos_id;self.suppressed=tuple(sorted(suppressed_ids))
        self.valid_inputs=frozenset(valid_input_ids);self.trace=trace;self.deadline=deadline;self.max_calls=max_calls
        self.calls=0;self.forward_calls=0;self.stopped=False;self.busy=False
        if not callable(trace) or eos_id in self.suppressed or eos_id not in self.valid_inputs:raise ValueError('EOS/trace contract')
        if len(set(self.suppressed))!=len(self.suppressed) or any(type(x) is not int or not 0<=x<provider.vocab_size for x in self.suppressed):raise ValueError('Output mask identity')
        if any(type(x) is not int or not 0<=x<provider.vocab_size for x in self.valid_inputs):raise ValueError('Input vocabulary identity')
        self.policy_identity=digest({'version':VERSION,'vocab':provider.vocab_size,'eos':eos_id,'suppressed':self.suppressed,
          'temperature':1,'top_p':1,'top_k':0,'provider':provider.identity})
    def guard(self):
        if self.stopped:raise RuntimeError('Terminal backend; retry forbidden')
        if time.monotonic()>=self.deadline:raise RuntimeError('Global deadline expired')
    def validate(self,raw):
        if not isinstance(raw,bytes):raise ValueError('Immutable serialized request required')
        q=json.loads(raw)
        expected={'receipt','role','phase','task_ids','input_ids','max_new_tokens','metadata','stream_id','policy'}
        if set(q)!=expected or q['role'] not in ('executor','proposer'):raise ValueError('Closed request schema')
        actor=q['role']=='proposer'
        if actor and q['phase']!='initial':raise PermissionError('No actor query access')
        if not q['task_ids'] or any(self.registry.split(key,q['phase'])!=('pilot' if q['phase']=='initial' else 'iid_query') for key in q['task_ids']):raise PermissionError('Task scope')
        if actor and tuple(q['task_ids'])!=tuple(self.registry.support):raise PermissionError('Actor uses exactly frozen support set')
        if not actor and len(q['task_ids'])!=1:raise ValueError('Executor task scope')
        ids=q['input_ids'];maximum=q['max_new_tokens']
        if not isinstance(ids,list) or not 1<=len(ids)<=2048 or any(type(x) is not int or x not in self.valid_inputs for x in ids):raise ValueError('Invalid input IDs')
        if type(maximum) is not int or not 1<=maximum<=(64 if actor else 512):raise ValueError('Generation cap')
        expected_policy={'sample':actor,'temperature':1,'top_p':1,'top_k':0,'eos_id':self.eos,'suppress_ids':list(self.suppressed)}
        if q['policy']!=expected_policy or type(q['policy']['sample']) is not bool:raise ValueError('Unexpected sampling policy')
        if actor and (not isinstance(q['stream_id'],str) or re.fullmatch('[0-9a-f]{64}',q['stream_id']) is None):raise ValueError('Actor stream identity')
        if not actor and q['stream_id'] is not None:raise ValueError('Greedy Executor has no sample stream')
        return q
    def generate(self,raw):
        past=None;logits=None;generated=[];logs=[];request=None;call_forwards=0
        try:
            self.guard()
            if self.busy or self.calls>=self.max_calls:raise RuntimeError('Single-writer/request cap')
            request=self.validate(raw);self.busy=True;self.calls+=1
            actor=request['role']=='proposer';device=self.provider.device
            devices=[] if device.type=='cpu' else [device.index]
            seed=int(hashlib.sha256(('42|'+request['stream_id']).encode()).hexdigest()[:16],16)&((1<<63)-1) if actor else None
            generator=torch.Generator(device=device).manual_seed(seed) if actor else None
            before_cpu=state_hash(torch.get_rng_state());before_local=state_hash(generator.get_state()) if actor else None
            cuda_state=None if device.type=='cpu' else torch.cuda.get_rng_state(device)
            before_cuda=None if cuda_state is None else state_hash(cuda_state)
            self.trace({'event':'begin','receipt':request['receipt'],'role':request['role'],'phase':request['phase'],
              'policy_identity':self.policy_identity,'prompt_tokens':len(request['input_ids']),'prompt_sha256':digest(request['input_ids']),
              'seed':seed,'local_rng_before':before_local,'CPU_rng_before':before_cpu,'CUDA_rng_before':before_cuda,
              'CPU_rng_state_base64':state_base64(torch.get_rng_state()),
              'CUDA_rng_state_base64':None if cuda_state is None else state_base64(cuda_state),
              'local_rng_state_base64':None if generator is None else state_base64(generator.get_state()),'cold_cache':True})
            processed=0;reason='length'
            with torch.inference_mode(),torch.random.fork_rng(devices=devices):
                for step in range(request['max_new_tokens']):
                    self.guard()
                    values=request['input_ids'] if step==0 else [generated[-1]]
                    ids=torch.tensor([values],dtype=torch.long,device=device)
                    before_attempts=self.provider.forward_attempts
                    try:logits,past=self.provider.step(ids,past,processed)
                    finally:
                        attempted=self.provider.forward_attempts-before_attempts;self.forward_calls+=attempted;call_forwards+=attempted
                    processed+=len(values)
                    lp,masked=masked_log_probs(logits,self.suppressed)
                    token=int(torch.multinomial(lp.exp(),1,generator=generator).item()) if actor else int(masked.argmax().item())
                    if token in self.suppressed:raise RuntimeError('Suppressed token selected')
                    probability=float(lp[token].item());generated.append(token)
                    if actor:logs.append(probability)
                    self.trace({'event':'token','receipt':request['receipt'],'step':step,'token_id':token,'logprob':probability,
                      'fed_input_tokens':len(values),'cache_tokens_after':processed,'first_step_cold':step==0})
                    if token==self.eos:reason='eos';break
            after_cpu=state_hash(torch.get_rng_state())
            if after_cpu!=before_cpu:raise RuntimeError('Torch global CPU RNG was not restored')
            after_cuda=None if device.type=='cpu' else state_hash(torch.cuda.get_rng_state(device))
            if after_cuda!=before_cuda:raise RuntimeError('Torch global CUDA RNG was not restored')
            local_after=state_hash(generator.get_state()) if actor else None
            self.trace({'event':'end','receipt':request['receipt'],'finish_reason':reason,'generated_tokens':len(generated),
              'sequence_logprob':sum(logs) if actor else None,'model_forward_calls':call_forwards,'processed_input_tokens':processed,
              'CPU_rng_after':after_cpu,'CUDA_rng_after':after_cuda,'local_rng_after':local_after,'cache_not_retained_by_backend':True})
            return {'generated_ids':generated,'input_tokens':len(request['input_ids']),'finish_reason':reason,'logprobs':logs,
              'model_forward_calls':call_forwards,'processed_input_tokens':processed}
        except BaseException as exc:
            self.stopped=True
            try:self.trace({'event':'failure','receipt':None if request is None else request['receipt'],
              'request_sha256':hashlib.sha256(raw).hexdigest() if isinstance(raw,bytes) else None,
              'reason':str(exc),'known_generated_tokens':len(generated),'known_forward_calls':call_forwards,'terminal':True})
            except BaseException:pass  # Preserve original error; caller ledger keeps the unknown reservation.
            raise
        finally:
            past=None;logits=None;self.busy=False
