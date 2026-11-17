"""One native NF4 load, bounded generation, shared-base isolated roles."""
import contextlib,math,os,subprocess,sys,time
from common import B,ROOT,UP,dump,append,read,digest

def generation_eos_ids(model,tokenizer):
    value=model.generation_config.eos_token_id
    values={int(x) for x in value} if isinstance(value,(tuple,list)) else {int(value)}
    if tokenizer.eos_token_id not in values:raise RuntimeError('Tokenizer/native EOS contract mismatch')
    return values

def loader_paths():
    sys.path.insert(0,str(ROOT/'bottleneck_diagnostics/format_proposer_probe_v1'))
    from probe_common import setup_paths
    setup_paths()

class Engine:
    def __init__(self,out,config):
        self.out,self.cfg,self.deadline=out,config,time.monotonic()+config['caps']['wall_seconds']
        self.count={k:0 for k in ('model_loads','proposer_requests','solver_requests','task_executions','new_tokens','teacher_forwards','backwards','updates','root_forwards')}
        self.last_host=0.;loader_paths()
        from probe_runtime import offline,fresh_host,verify_native,load_real_model
        offline();self.host_fn=fresh_host
        fresh_host(out,'admission_preimport.json',self.deadline)
        spec=read(B/'MODEL_SPEC.json')
        import importlib.metadata
        for name,version in spec['versions'].items():
            if importlib.metadata.version(name)!=version:raise RuntimeError('Pinned dependency changed: '+name)
        verify_native(spec,out,self.deadline)
        os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',TOKENIZERS_PARALLELISM='false')
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1);self.torch=torch
        torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
        from transformers import AutoTokenizer
        self.tok=AutoTokenizer.from_pretrained(spec['native_path'],local_files_only=True,trust_remote_code=False)
        gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=10).strip().splitlines()[0])
        dump(out/'GPU_ADMISSION.json',{'free_MiB':gpu,'minimum_MiB':4096})
        if gpu<4096:raise RuntimeError('GPU admission failed')
        self.add('model_loads');base=load_real_model(torch,spec,out,self.deadline)
        from peft import LoraConfig,get_peft_model
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0,target_modules=['q_proj','v_proj'],bias='none',task_type='CAUSAL_LM'),autocast_adapter_dtype=True)
        self.model.config.use_cache=False
        self.eos_ids=generation_eos_ids(self.model,self.tok)
        from roles import Roles,parameter_hash,policy_context
        self.roles=Roles(torch,self.model);self.params=self.roles.params
        if sum(p.numel() for p in self.params)!=1605632 or any(p.dtype!=torch.float32 for p in self.params):raise RuntimeError('Fresh FP32 LoRA layout mismatch')
        self.base_sha=parameter_hash(torch,self.model,False);self.context_sha=policy_context(torch,self.model,self.base_sha)
        self.initial=[p.detach().cpu().clone() for p in self.params]
        torch.save(self.initial,out/'initial_fresh_adapter.pt')
        dump(out/'MODEL_IDENTITY.json',{'base_and_quant_sha256':self.base_sha,'policy_context_sha256':self.context_sha,
             'adapter_sha256':self.adapter_sha(),'fresh_adapter':True,'historical_adapters_loaded':False,
             'prepare_model_for_kbit_training_called':False,'lora_parameters':sum(p.numel() for p in self.params),
             'native_generation_eos_ids':sorted(self.eos_ids),'tokenizer_pad_id':self.tok.pad_token_id})
        self.model.register_forward_pre_hook(lambda *args,**kw:self.roles.check(),with_kwargs=True)
    def add(self,key,n=1):
        self.guard()
        if key in self.cfg['caps'] and self.count[key]+n>self.cfg['caps'][key]:
            append(self.out/'BUDGET_REJECTED.jsonl',{'counter':key,'completed_or_started':self.count[key],'rejected_increment':n})
            raise RuntimeError('Budget exceeded '+key)
        self.count[key]+=n
        append(self.out/'COUNTERS.jsonl',{'time':time.time(),'counter':key,'value':self.count[key]})
    def guard(self):
        if time.monotonic()>=self.deadline:raise TimeoutError('Whole GPU stage wall limit')
        if hasattr(self,'torch') and self.torch.cuda.is_initialized() and time.monotonic()-self.last_host>30:
            from supervision import host_snapshot,headroom_gib
            self.last_host=time.monotonic();snapshot=host_snapshot(timeout=10)
            append(self.out/'MEMORY.jsonl',snapshot)
            if headroom_gib(snapshot)<4:raise RuntimeError('Runtime host commit below4GiB')
    def task(self,key):self.add('task_executions')
    def adapter_sha(self):
        from roles import parameter_hash
        return parameter_hash(self.torch,self.model,True)
    def reset(self):
        with self.torch.no_grad():
            for p,x in zip(self.params,self.initial):p.copy_(x.to(p.device))
        self.roles.freeze()
    def optimizer(self):
        c=self.cfg['optimizer']
        return self.torch.optim.AdamW(self.params,lr=c['lr'],weight_decay=c['weight_decay'],betas=tuple(c['betas']),eps=c['eps'],foreach=False,fused=False)
    def generate(self,messages,role,seed,key,temperature=.6,top_p=.95,top_k=20,limit=None):
        from objectives import sampling_support,sampled_logp
        self.add('proposer_requests' if role=='proposer' else 'solver_requests')
        ids=self.tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
        if len(ids)>self.cfg['caps']['prompt_tokens']:raise RuntimeError('Prompt cap; do not truncate')
        maximum=self.cfg['caps']['proposer_new_tokens' if role=='proposer' else 'solver_new_tokens']
        if limit is not None:maximum=min(maximum,limit)
        t=self.torch;generator=t.Generator(device='cpu').manual_seed(seed)
        supports=[];logps=[];completion=[];past=None;fed=ids;before=self.adapter_sha()
        eos_ids=self.eos_ids
        with self.roles.use(role):
            for i in range(maximum):
                self.guard();self.count['root_forwards']+=1
                if self.count['new_tokens']>=self.cfg['caps']['new_tokens']:raise RuntimeError('New token budget exhausted before forward')
                result=self.model(input_ids=t.tensor([fed],device='cuda'),past_key_values=past,use_cache=True,return_dict=True,logits_to_keep=1)
                past=result.past_key_values;logits=result.logits[0,-1]
                if temperature==0:
                    support=[int(logits.argmax())];token=support[0];lp=0.
                else:
                    support=sampling_support(logits,temperature,top_k,top_p).detach().cpu().tolist()
                    probs=(logits.float()[support]/temperature).softmax(-1).cpu()
                    token=support[int(t.multinomial(probs,1,generator=generator))]
                    lp=float(sampled_logp(logits,token,support,temperature))
                logps.append(lp);supports.append(support);completion.append(token)
                self.add('new_tokens');fed=[token]
                if token in eos_ids:break
        del past,result
        if self.adapter_sha()!=before:raise RuntimeError('Generation mutated adapter')
        text=self.tok.decode(completion,skip_special_tokens=True)
        data={'key':key,'role':role,'seed':seed,'messages':messages,'prompt_ids':ids,'completion_ids':completion,
              'text':text,'supports':supports,'old_logps':logps,'truncated':completion[-1] not in eos_ids,
              'parameter_sha256':before,'policy_context_sha256':self.context_sha,
              'sampling':{'temperature':temperature,'top_p':top_p,'top_k':top_k,'max_new_tokens':maximum}}
        dump(self.out/(key+'_generation.json'),data)
        return data
    def solver(self,messages,kw,seed,key):
        if not isinstance(messages,list) or any(set(m)!={'role','content'} or not isinstance(m['content'],str) for m in messages):raise RuntimeError('Unsupported local Solver message schema')
        # Explicit budget adaptation: original harness may request 32768; local cap384 is logged.
        temperature=float(kw.get('temperature',.7));top_p=float(kw.get('top_p',.95));top_k=int(kw.get('top_k',20));limit=int(kw.get('max_tokens',384))
        if not 0<=temperature<=2 or not 0<top_p<=1 or not 1<=top_k<=20 or limit<1:raise RuntimeError('Unsupported Solver sampling request')
        append(self.out/'SOLVER_CAP_ADAPTATIONS.jsonl',{'key':key,'requested_kwargs':kw,'local_cap':384,'temperature':temperature})
        return self.generate(messages,'solver',seed,f'solver_{self.count["solver_requests"]+1:03d}',temperature,top_p,top_k,limit)['text']
    def final(self):
        from roles import parameter_hash
        final=parameter_hash(self.torch,self.model,False)
        if final!=self.base_sha:raise RuntimeError('Frozen Solver base changed')
        return {'counts':self.count,'base_sha256_before':self.base_sha,'base_sha256_after':final,
                'no_parameters_trainable_outside_role':not any(p.requires_grad for p in self.model.parameters()),
                'GPU_max_allocated':self.torch.cuda.max_memory_allocated()}
