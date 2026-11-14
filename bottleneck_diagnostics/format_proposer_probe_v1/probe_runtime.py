"""Deferred loading: all prompt contracts pass before the one REAL model load."""
import json,os,socket,time,types
from pathlib import Path
from probe_common import B,ROOT,OLD,sha,read,dump,setup_paths
setup_paths()

def offline():
    def deny(*a,**kw):raise RuntimeError('Network denied in diagnostic')
    socket.socket.connect=deny;socket.create_connection=deny;socket.getaddrinfo=deny
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
      HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1',
      OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')

def fresh_host(out,name,deadline):
    from supervision import host_snapshot,headroom_gib
    if deadline-time.monotonic()<10:raise RuntimeError('Insufficient host-query window')
    memory=host_snapshot(timeout=10);dump(Path(out)/name,memory)
    if time.monotonic()>=deadline or headroom_gib(memory)<12:raise RuntimeError('Fresh import/load admission below12GiB or late')
    return memory

def load_codec(model_spec,cpu=False):
    import importlib.metadata
    for name,version in model_spec['versions'].items():
        if importlib.metadata.version(name)!=version:raise RuntimeError('Pinned dependency mismatch: '+name)
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if cpu:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or torch.cuda.is_initialized():raise RuntimeError('CPU check CUDA exposure')
        def deny(*a,**kw):raise RuntimeError('CUDA init forbidden in CPU integration')
        torch.cuda._lazy_init=deny
    from transformers import AutoTokenizer
    from codec import HFCodec
    native=Path(model_spec['native_path']);assets={n:sha(native/n) for n in ('tokenizer.json','tokenizer_config.json','config.json')}
    if assets!=read(OLD.parent/'gsm8k_tokenizer_v1/RESULTS.json')['asset_sha256']:raise RuntimeError('Tokenizer identity')
    tok=AutoTokenizer.from_pretrained(str(native),local_files_only=True,trust_remote_code=False)
    codec=HFCodec(tok,read(native/'tokenizer_config.json'),read(native/'config.json'),assets)
    return torch,codec

def verify_native(model_spec,out,deadline):
    native=Path(model_spec['native_path'])
    if any((native/n).exists() for n in ('adapter_config.json','adapter_model.safetensors')):raise RuntimeError('No adapters permitted')
    for row in model_spec['native_files']:
        if time.monotonic()>=deadline:raise RuntimeError('Native verification deadline')
        path=native/row['name']
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise RuntimeError('Native source mismatch')
    dump(Path(out)/'native_verified.json',{'files':model_spec['native_files']})

def load_real_model(torch,model_spec,out,deadline):
    fresh_host(out,'preload_memory.json',deadline)
    if not torch.cuda.is_available():raise RuntimeError('No CUDA; no fallback')
    prop=torch.cuda.get_device_properties(0)
    if prop.name!=model_spec['GPU_name'] or not 7*1024**3<=prop.total_memory<=9*1024**3:raise RuntimeError('Wrong GPU identity')
    metadata={'name':prop.name,'total_bytes':prop.total_memory,'free_before_load':torch.cuda.mem_get_info(0)[0]}
    from transformers import AutoModelForCausalLM,BitsAndBytesConfig
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    dump(Path(out)/'model_load_attempt.json',{'attempt':1,'revision':model_spec['revision']})
    model=AutoModelForCausalLM.from_pretrained(model_spec['native_path'],local_files_only=True,trust_remote_code=False,
      quantization_config=quant,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    model.eval();model.requires_grad_(False)
    if getattr(model,'peft_config',None) or model.training or any(p.requires_grad for p in model.parameters()):raise RuntimeError('Model not frozen base')
    if time.monotonic()>=deadline:raise RuntimeError('Deadline after model load')
    torch.cuda.reset_peak_memory_stats(0)
    dump(Path(out)/'model_metadata.json',{'model_loads':1,'tokenizer_loads':1,'revision':model_spec['revision'],'GPU':metadata})
    return model

class Counted:
    def __init__(self,base,trace,deadline,cpu=False):
        self.base=base;self.config=base.config;self.training=base.training;self.trace=trace;self.deadline=deadline
        self.attempts=0;self.fed=0;self.cpu=cpu
    def parameters(self):return self.base.parameters()
    def __call__(self,**kw):
        n=kw['input_ids'].shape[1]
        if time.monotonic()>=self.deadline or self.attempts>=4608 or self.fed+n>37360:raise RuntimeError('Root attempt/input/deadline cap')
        if self.cpu:
            import resource
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>1536*1024:raise RuntimeError('CPU RSS cap')
        self.attempts+=1;self.fed+=n
        self.trace({'event':'root_forward_attempt','attempt':self.attempts,'input_tokens':n,'total_fed_tokens':self.fed})
        return self.base(**kw)

class ScriptedCache:
    def __init__(self,tokens):self.tokens=tuple(tokens)
    def get_seq_length(self):return len(self.tokens)

class ScriptedCallable:
    training=False
    def __init__(self,torch,codec):self.torch=torch;self.config=types.SimpleNamespace(vocab_size=codec.embedding_size);self.target=();self.prompt_length=0;self.calls=0
    def parameters(self):return iter(())
    def __call__(self,**kw):
        self.calls+=1
        if self.calls>1024 or kw['input_ids'].device.type!='cpu':raise RuntimeError('CPU scripted cap/device')
        added=tuple(kw['input_ids'][0].tolist());past=kw['past_key_values'];tokens=added if past is None else past.tokens+added
        index=len(tokens)-self.prompt_length
        if not 0<=index<len(self.target):raise RuntimeError('Scripted target alignment')
        logits=self.torch.full((1,1,self.config.vocab_size),-20.,dtype=self.torch.float32)
        logits[0,0,self.target[index]]=20.
        return types.SimpleNamespace(logits=logits,past_key_values=ScriptedCache(tokens))

def backend_for(model,torch,codec,registry,trace,deadline,device,cpu=False):
    from decoder import Backend,TorchProvider
    counted=Counted(model,trace,deadline,cpu=cpu);provider=TorchProvider(counted,device,'QWEN3_1.7B_FROZEN_'+('SCRIPTED_CPU' if cpu else 'REAL_NF4'))
    backend=Backend(provider,registry,codec.eos_id,codec.special_ids-{codec.eos_id},codec.valid_ids,trace,deadline,max_calls=16)
    return backend,counted
