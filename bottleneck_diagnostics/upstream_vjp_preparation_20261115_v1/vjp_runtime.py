"""Deferred REAL NF4+LoRA context; import alone does not initialize CUDA."""
import hashlib,importlib.metadata,os,time
from vjp_common import B,ROOT,CHECKPOINT,CAPS,read,sha,dump,setup
def load_context(out,deadline):
    setup()
    from interface_runtime import offline,fresh_host,verify_native
    offline();spec=read(B/'MODEL_SPEC.json');fresh_host(out,'preimport_memory.json',deadline);verify_native(spec,out,deadline)
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    for name,version in spec['versions'].items():
        if importlib.metadata.version(name)!=version:raise RuntimeError('Pinned version '+name)
    import random,numpy as np,torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(42);np.random.seed(42);torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True,warn_only=True)
    counts={'model_loads':0,'tokenizer_loads':0,'checkpoint_installs':0,'root_forward_attempts':0,'root_forwards':0,'actual_input_tokens':0,'optimizer_construction_attempts':0,'updates':0}
    def deny_optimizer(*args,**kwargs):counts['optimizer_construction_attempts']+=1;raise RuntimeError('Optimizer construction forbidden in zero-update scope')
    torch.optim.Optimizer.__init__=deny_optimizer
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no fallback')
    props=torch.cuda.get_device_properties(0)
    if props.name!=spec['GPU_name'] or not 7*1024**3<=props.total_memory<=9*1024**3:raise RuntimeError('Wrong GPU')
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training,LoraConfig,get_peft_model
    import harness_rsi_4060_smoke as original
    from bottleneck_diagnostics.objectives import STATES
    native=spec['native_path'];tok=AutoTokenizer.from_pretrained(native,local_files_only=True,trust_remote_code=False);counts['tokenizer_loads']+=1
    ids=original.action_ids(tok)
    if ids!=[15,16]:raise RuntimeError('Two restricted action token IDs')
    pairs=[(s,j) for s in STATES for j in (0,1)];inputs=read(B/'PREPARED_INPUTS.json')
    for i,(s,j) in enumerate(pairs):
        rebuilt=tok.apply_chat_template([{'role':'user','content':original.prompt(s,j)}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
        if rebuilt!=inputs[i]['input_ids']:raise RuntimeError('Input mismatch before model load')
    lengths=[len(row['input_ids']) for row in inputs]
    if sum(lengths)*4!=2352:raise RuntimeError('2352 token envelope')
    fresh_host(out,'preload_memory.json',deadline)
    dump(out/'model_load_attempt.json',{'attempt':1,'LoRA_rank':8,'alpha':16,'dropout':0,'mode':'original train/gradient checkpointing/SDPA'})
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(native,local_files_only=True,trust_remote_code=False,quantization_config=quant,torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    counts['model_loads']+=1;model.config.use_cache=False;model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,target_modules=['q_proj','v_proj'],bias='none',task_type='CAUSAL_LM'));model.train()
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad];params=[p for _,p in named]
    if not model.is_loaded_in_4bit or sum(p.numel() for p in params)!=1605632 or any(p.dtype!=torch.float32 for p in params) or any(not p.is_cuda for p in model.parameters()):raise RuntimeError('Original trainable NF4 layout/dtype/device')
    expected_layout=read(ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/environment.json')['layout']
    layout=[{'name':name,'shape':list(p.shape),'numel':p.numel()} for name,p in named]
    if layout!=expected_layout:raise RuntimeError('Parameter order/shape mismatch')
    snap=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    if snap['layout']!=layout:raise RuntimeError('Snapshot layout')
    with torch.no_grad():
        for p,x in zip(params,snap['weights']):p.copy_(x.to(p.device))
    counts['checkpoint_installs']+=1;rng=snap['rng'];del snap
    expected=np.asarray([r['probabilities'] for r in read(B/'ENDPOINT.json')['states']]).reshape(8,2)
    class Context:
        kind='REAL_NF4';cpu_fixture=False;parameters=params;input_lengths=lengths;expected_probabilities=expected
        def parameter_hash(self):return hashlib.sha256(b''.join(p.detach().float().cpu().numpy().tobytes() for p in self.parameters)).hexdigest()
        def restore(self):
            random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['cpu']);torch.cuda.set_rng_state_all(rng['cuda'])
        def rng_hash(self):
            return {'CPU':hashlib.sha256(bytes(torch.get_rng_state().tolist())).hexdigest(),'CUDA':hashlib.sha256(bytes(torch.cuda.get_rng_state(0).cpu().tolist())).hexdigest()}
        def event(self,value):
            with (out/'events.jsonl').open('a') as f:
                import json
                f.write(json.dumps({'observed_unix':time.time(),**value},allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
        def guard(self):
            if time.monotonic()>=deadline:raise RuntimeError('REAL context deadline')
            if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())>CAPS['artifact_bytes']:raise RuntimeError('512MiB artifacts')
        def forward(self,i,path):
            self.active_pair=i;self.active_path=path
            try:return original.choice_logits(model,tok,*pairs[i],ids)
            finally:self.active_pair=None
        def synchronize(self,path):torch.cuda.synchronize()
        def root_counts(self):return {'attempts':counts['root_forward_attempts'],'completed':counts['root_forwards'],'input_tokens':counts['actual_input_tokens']}
        def runtime_counts(self):return dict(counts)
        def resource_snapshot(self):
            import resource
            return {'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'GPU_allocated_bytes':torch.cuda.memory_allocated(0),
              'GPU_reserved_bytes':torch.cuda.memory_reserved(0),'GPU_peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'GPU_peak_reserved_bytes':torch.cuda.max_memory_reserved(0)}
    ctx=Context();ctx.layout=layout;ctx.active_pair=None
    if ctx.parameter_hash()!='267bac393839099c5323eb42d118582fe7313f833bb5279a4c6618c1d968408c':raise RuntimeError('Snapshot value hash')
    def pre(m,args,kwargs):
        ctx.guard()
        if ctx.active_pair is None or counts['root_forward_attempts']>=32:raise RuntimeError('Unowned/extra root forward')
        actual=int(kwargs['input_ids'].shape[-1])
        if actual!=lengths[ctx.active_pair]:raise RuntimeError('Actual tokenizer length')
        counts['root_forward_attempts']+=1;counts['actual_input_tokens']+=actual
    def post(m,args,result):counts['root_forwards']+=1
    model.register_forward_pre_hook(pre,with_kwargs=True);model.register_forward_hook(post)
    dump(out/'environment.json',{'versions':spec['versions'],'GPU':props.name,'CUDA':torch.version.cuda,'LoRA_layout':layout,
      'model_mode':'train; dropout0; gradient_checkpointing=True; SDPA deterministic warn_only','precision':'original NF4 BF16 compute, float32 trainable params/logits',
      'no_optimizer':True,'root_forward_definition':'PEFT model root; internal checkpoint recomputation belongs to backward cost, not extra pair request'})
    return ctx
