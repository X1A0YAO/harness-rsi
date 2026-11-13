"""Deferred component construction. REAL branch is source only until new approval."""
import json,os,socket,sys,time,types
from pathlib import Path
from common import B,ROOT,sha,dump

def components(mode,scope,out,deadline):
    def deny(*args,**kwargs):raise RuntimeError('Network/CPU-fixture CUDA denied')
    socket.socket.connect=deny;socket.create_connection=deny;socket.getaddrinfo=deny
    if mode=='CPU_FIXTURE':
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU mode cannot expose CUDA')
        import resource
        resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
        def audit(event,args):
            if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):
                raise RuntimeError('CPU fixture weight-file read denied')
        sys.addaudithook(audit)
    else:
        from supervision import host_snapshot,headroom_gib
        memory=host_snapshot(timeout=min(10,max(.01,deadline-time.monotonic())));dump(out/'preimport_memory.json',memory)
        if headroom_gib(memory)<12:raise RuntimeError('Fresh import admission below12GiB')
        native=Path(scope['native_path'])
        if any((native/name).exists() for name in ('adapter_config.json','adapter_model.safetensors')):raise RuntimeError('Pilot must use base, no adapters')
        for row in scope['native_files']:
            if time.monotonic()>=deadline:raise RuntimeError('Native verification deadline')
            if (native/row['name']).stat().st_size!=row['bytes'] or sha(native/row['name'])!=row['sha256']:raise RuntimeError('Native asset identity')
        dump(out/'native_verified.json',{'files':scope['native_files']})
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
      HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1',
      OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if mode=='REAL':os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
    import torch
    import importlib.metadata
    required=scope['versions'] if mode=='REAL' else {k:scope['versions'][k] for k in ('torch','transformers')}
    for package,version in required.items():
        if importlib.metadata.version(package)!=version:raise RuntimeError('Pinned dependency version changed: '+package)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if mode=='CPU_FIXTURE':
        if torch.cuda.is_initialized():raise RuntimeError('Unexpected CUDA init')
        torch.cuda._lazy_init=deny
    from transformers import AutoTokenizer
    token_folder=B.parent/'gsm8k_tokenizer_v1';sys.path.insert(0,str(token_folder))
    from codec import HFCodec
    native=Path(scope['native_path']);assets={n:sha(native/n) for n in ('tokenizer.json','tokenizer_config.json','config.json')}
    expected=json.loads((token_folder/'RESULTS.json').read_text());assert assets==expected['asset_sha256']
    tokenizer=AutoTokenizer.from_pretrained(str(native),local_files_only=True,trust_remote_code=False)
    codec=HFCodec(tokenizer,json.loads((native/'tokenizer_config.json').read_text()),json.loads((native/'config.json').read_text()),assets)
    if mode=='CPU_FIXTURE':
        model=ScriptedCallable(torch,codec);device='cpu';metadata={'kind':'PARAMETER_FREE_SCRIPTED_CPU_NO_LANGUAGE_MODEL','CUDA_initialized':False}
    else:
        from transformers import AutoModelForCausalLM,BitsAndBytesConfig
        memory=host_snapshot(timeout=min(10,max(.01,deadline-time.monotonic())));dump(out/'preload_memory.json',memory)
        if headroom_gib(memory)<12:raise RuntimeError('Fresh model admission below12GiB')
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU fallback')
        prop=torch.cuda.get_device_properties(0)
        if '4060' not in prop.name or not 7*1024**3<=prop.total_memory<=9*1024**3:raise RuntimeError('Unexpected reviewed GPU')
        metadata={'kind':'REAL_QWEN3_NF4_FROZEN','GPU_name':prop.name,'GPU_total_bytes':prop.total_memory,
          'GPU_free_before_load':torch.cuda.mem_get_info(0)[0]}
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
        model=AutoModelForCausalLM.from_pretrained(str(native),local_files_only=True,trust_remote_code=False,
          quantization_config=quant,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
        model.eval();model.requires_grad_(False)
        if getattr(model,'peft_config',None):raise RuntimeError('Unexpected adapter state')
        device='cuda:0'
    dump(out/'component_metadata.json',{'mode':mode,'metadata':metadata,'codec_identity':codec.identity,
      'tokenizer_loads':1,'actual_language_model_loads':1 if mode=='REAL' else 0,'model_weight_revision':scope['model_revision']})
    return torch,model,codec,device,metadata

class ScriptedCache:
    def __init__(self,tokens):self.tokens=tuple(tokens)
    def get_seq_length(self):return len(self.tokens)

class ScriptedCallable:
    """No nn.Module or parameters: fixed token targets, NOT a benchmark model."""
    training=False
    def __init__(self,torch,codec):
        self.torch=torch;self.codec=codec;self.config=types.SimpleNamespace(vocab_size=codec.embedding_size)
        self.calls=0;self.suffix=codec.encode('<|im_start|>assistant\n<think>\n\n</think>\n\n')
    def parameters(self):return iter(())
    def __call__(self,**kw):
        self.calls+=1
        if self.calls>1024 or kw['input_ids'].device.type!='cpu':raise RuntimeError('CPU fixture bound')
        added=tuple(kw['input_ids'][0].tolist());past=kw['past_key_values']
        tokens=added if past is None else past.tokens+added
        ends=[i+len(self.suffix) for i in range(len(tokens)-len(self.suffix)+1) if tokens[i:i+len(self.suffix)]==self.suffix]
        if not ends:raise RuntimeError('Fixture assistant boundary missing')
        length=ends[-1];prompt=self.codec.decode(tokens[:length])
        actor='TARGET SLOT:' in prompt
        if actor:
            text='Compute carefully without unrelated text.' if 'TARGET SLOT: draft_instruction' in prompt else 'Verify arithmetic and return only the final answer.'
        elif 'MOCK_query' in prompt and 'Compute carefully without unrelated text.' not in prompt and 'Verify arithmetic and return only the final answer.' not in prompt:text='#### 43'
        elif 'Compute carefully without unrelated text.' in prompt or 'Verify arithmetic and return only the final answer.' in prompt:text='#### 42'
        elif 'MOCK_support' in prompt and ('Solve the problem and give the final number.' in prompt or 'Check the draft and return the correct number.' in prompt):text='\t'*768
        else:text='#### 41'
        target=tuple(self.codec.encode(text))+(self.codec.eos_id,);keep=kw['logits_to_keep']
        logits=self.torch.full((1,keep,self.config.vocab_size),-20.,dtype=self.torch.float32,device='cpu')
        if logits.numel()*logits.element_size()>64*1024**2:raise RuntimeError('Fixture logits size')
        for j,position in enumerate(range(len(tokens)-keep,len(tokens))):
            step=position-(length-1)
            chosen=target[step] if 0<=step<len(target) else self.codec.eos_id
            logits[0,j,chosen]=20.
        return types.SimpleNamespace(logits=logits,past_key_values=ScriptedCache(tokens) if kw['use_cache'] else None)

class FixtureCatalog:
    kind='HANDWRITTEN_QUESTIONS_AND_LABELS_NOT_GSM8K_EVALUATION'
    def __init__(self,registry):self.registry=registry;self.scores=0
    def public_task(self,key,phase):
        self.registry.split(key,phase);label='support' if phase=='initial' else 'query'
        return {'id':key,'question':'MOCK_'+label+' problem '+key.rsplit('/',1)[-1]}
    def score(self,key,response,phase):
        self.registry.split(key,phase);self.scores+=1
        from score import score,parse_number
        return score(response,parse_number('42' if phase=='initial' else '43'))
