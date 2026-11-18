"""Response-only QLoRA and frozen Base/adapter evaluation on a separate task split."""
import sys

from experiment_bootstrap import (HERE,PAPER,FAMILIES,GPU,load_engine,read,sha,digest,dump,
                                  evaluate_seed,sample_arms,get_lock)
from common import append
from roles import Roles,parameter_hash

sys.path.append(str(PAPER/'base_sft_grpo_v1'))
from sft import encode, response_loss, step


def adapter(model,r,alpha):
    from peft import LoraConfig,get_peft_model
    conf=LoraConfig(r=r,lora_alpha=alpha,lora_dropout=0.,target_modules=['q_proj','v_proj'],
                    bias='none',task_type='CAUSAL_LM')
    return get_peft_model(model,conf,autocast_adapter_dtype=True)


class TrainGPU(GPU):
    arm='base'

    def attach(self, cfg):
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.model.config.use_cache=False
        self.model=adapter(self.model,cfg['r'],cfg['alpha'])
        self.roles=Roles(self.torch,self.model)
        self.params=self.roles.params
        if any(p.dtype!=self.torch.float32 for p in self.params) or sum(p.numel() for p in self.params)!=2949120:
            raise RuntimeError('Unexpected 4B LoRA trainable layout')
        self.layer_frozen_sha=parameter_hash(self.torch,self.model,False)
        self.count['teacher_forwards']=0
        self.model.register_forward_pre_hook(lambda *_:self.roles.check())

    def adapter_sha(self):
        return parameter_hash(self.torch,self.model,True)

    def generate(self,messages,role,seed,key,settings):
        borrowed=self.roles.use('solver' if role=='solver' or self.arm=='base' else 'proposer')
        with borrowed:
            kind=self.roles.current
            append(self.out/'GENERATION_ROLES.jsonl',{'key':key,'role':role,'guarded_role':kind,
                  'adapter_active':kind=='proposer','uid':self.arm})
            return super().generate(messages,role,seed,key,settings)

    def final(self):
        t=self.torch
        if self.layer_frozen_sha!=parameter_hash(t,self.model,False) or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError('Frozen QLoRA backbone or role isolation changed')
        return {'counts':self.count,'frozen_backbone_sha256':self.layer_frozen_sha,
                'adapter_sha256':self.adapter_sha(),'peak_allocated_mib':t.cuda.max_memory_allocated()/1024**2,
                'peak_reserved_mib':t.cuda.max_memory_reserved()/1024**2}


def checkpoint(engine,out):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    directory=out/'adapter'
    directory.mkdir()
    engine.model.save_pretrained(directory,safe_serialization=True)
    receipt={'sha256':{p.name:sha(p) for p in directory.iterdir() if p.is_file()},
             'parameter_sha256':engine.adapter_sha()}
    # Clear the live LoRA, then populate it from the exact saved PEFT checkpoint.
    with engine.torch.no_grad():
        for p in engine.params:
            p.zero_()
    if engine.adapter_sha()==receipt['parameter_sha256']:
        raise RuntimeError('Clear-before-reload did not change adapter')
    name='adapter_model.safetensors'
    if sha(directory/name)!=receipt['sha256'][name]:
        raise RuntimeError('Adapter serialization bytes changed before reload')
    set_peft_model_state_dict(engine.model,load_file(directory/name))
    engine.roles.freeze()
    if engine.adapter_sha()!=receipt['parameter_sha256']:
        raise RuntimeError('Checkpoint reload does not reproduce trained parameters')
    dump(directory/'IDENTITY.json',receipt)
    return receipt


def train_and_evaluate(cfg,lock,out,parent):
    selection=read(HERE/'SELECTION.json')
    checked=read(HERE/'SFT_CPU.json')
    if (checked['status']!='PASS' or not selection['selected'] or
        checked['selection_sha256']!=sha(HERE/'SELECTION.json') or
        checked['sft_sha256']!=sha(HERE/'supervised.py') or
        selection['screen_results_sha256']!=sha(HERE/'screen/RESULTS.json')):
        raise RuntimeError('Frozen SFT dataset/gate not available')
    engine=load_engine(cfg,lock,out,'train',TrainGPU)
    cfgs=lock['SFT']
    pairs=[]
    for row in selection['selected']:
        prefix,answer=encode(engine.tokenizer,row['messages'],row['assistant'],
                             cfg['caps']['prompt_tokens'],cfgs['max_completion_tokens'])
        rec=checked['encoded'][row['key']]
        if digest(prefix)!=rec['prefix_sha256'] or digest(answer)!=rec['completion_sha256']:
            raise RuntimeError('Tokenized supervision differs from CPU gate')
        pairs.append((row['key'],prefix,answer))
    engine.attach(cfgs)
    initial=engine.adapter_sha()
    optimizer=engine.torch.optim.AdamW(engine.params,lr=cfgs['lr'],weight_decay=0.,foreach=False,
                                        betas=(.9,.999),eps=1e-8,fused=False)
    for epoch in range(1,cfgs['epochs']+1):
        for key,prefix,answer in pairs:
            x=step(engine,optimizer,prefix,answer)
            append(out/'SFT_STEPS.jsonl',dict(x,epoch=epoch,key=key,update=engine.count['updates']))
            print('SFT',epoch,key,'loss',round(x['loss'],6),'grad',round(x['grad_norm'],6),flush=True)
    if engine.count['updates']!=selection['forwards_allowed']:
        raise RuntimeError('Unexpected number of SFT updates')
    receipt=checkpoint(engine,out)
    dump(out/'TRAINING_SEALED.json',{'initial_adapter_sha256':initial,'checkpoint':receipt,
        'samples':len(pairs),'updates':engine.count['updates'],'score_data_sha256':lock['sha256']['FINAL_DATA.json']})
    del optimizer
    engine.model.zero_grad(set_to_none=True)
    engine.torch.cuda.empty_cache()
    # The final prompts and task rows enter this worker only after the checkpoint has been sealed.
    data=read(HERE/'FINAL_DATA.json')
    seed={f:evaluate_seed(parent,f,'feedback',data,engine,out) for f in FAMILIES}
    res=sample_arms(engine,out,data,seed,parent,('base','sft'),[],lock['seeds']['final'])
    if engine.adapter_sha()!=receipt['parameter_sha256']:
        raise RuntimeError('Frozen A/B changed the trained adapter')
    res.update(telemetry=engine.final(),checkpoint=receipt)
    return res


def cpu():
    import torch
    from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
    from torch.nn.functional import cross_entropy

    lock=get_lock('train')
    chosen=read(HERE/'SELECTION.json')
    if not chosen['selected']:
        raise RuntimeError('No eligible supervision')
    tok=AutoTokenizer.from_pretrained(lock['identity']['model_manifest']['tokenizer_path'],
                                      local_files_only=True,trust_remote_code=False)
    encoded={}
    for r in chosen['selected']:
        if digest(r['assistant'])!=r['target_sha256']:
            raise RuntimeError('Supervision text changed')
        prefix,answer=encode(tok,r['messages'],r['assistant'],6144,lock['SFT']['max_completion_tokens'])
        encoded[r['key']]={'prefix_sha256':digest(prefix),'completion_sha256':digest(answer),
                             'prefix_tokens':len(prefix),'completion_tokens':len(answer)}
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=41,hidden_size=32,intermediate_size=64,
              num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,attention_dropout=0.))
    model=adapter(model,2,4)
    role=Roles(torch,model)
    p,c=[2,3,4,5],[6,7,8,9]
    root=parameter_hash(torch,model,False)
    with role.use('proposer',grad=True):
        a=response_loss(model,p,c)
        dense=model(input_ids=torch.tensor([p+c[:-1]]),use_cache=False).logits
        b=cross_entropy(dense[0,len(p)-1:].float(),torch.tensor(c))
        assert torch.allclose(a,b,atol=1e-6,rtol=1e-6)
        a.backward()
        assert sum(float(x.grad.abs().sum()) for x in role.params if x.grad is not None)>0
        assert all('lora_' in n for n,x in model.named_parameters() if x.grad is not None)
    with role.use('solver'):
        assert all(m.disable_adapters for m in role.layers)
        assert all(not x.requires_grad for x in model.parameters())
    assert all(not x.requires_grad for x in model.parameters())
    assert root==parameter_hash(torch,model,False)
    dump(HERE/'SFT_CPU.json',{'status':'PASS','encoded':encoded,
        'completion_only_loss_matches_dense':True,'adapter_exclusive_gradients':True,
        'base_role_adapter_off_and_frozen':True,'sft_sha256':sha(HERE/'supervised.py'),
        'selection_sha256':sha(HERE/'SELECTION.json')})
    print('SFT CPU PASS: response-only loss and PEFT roles, exact full reply lengths.',flush=True)


if __name__=='__main__':
    cpu()
