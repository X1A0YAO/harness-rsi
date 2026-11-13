"""16 pair forwards, 8 margin backwards, no optimizer and no parameter update."""
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
import traceback
from .common import BASE,ROOT,OUT,check,dump,digest,host_snapshot,headroom_gib
from .geometry import weights,project

COUNTS={'model_load_attempts':0,'model_loads':0,'adapter_load_attempts':0,'adapter_loads':0,
        'no_grad_forward_attempts':0,'no_grad_forwards':0,'grad_forward_attempts':0,'grad_forwards':0,
        'top_level_forward_calls':0,'backward_attempts':0,'backwards':0,'input_tokens':0,
        'optimizer_creations':0,'optimizer_updates':0,'parameter_perturbations':0,'evaluator_calls':0,'paid_api_calls':0}

def event(name,**kwargs):
    with (OUT/'events.jsonl').open('a') as f:
        f.write(json.dumps({'time':time.time(),'event':name,'accounting':dict(COUNTS),**kwargs},allow_nan=False)+'\n')

def main():
    plan,old,auth=check()
    receipt=json.loads((OUT/'admission.json').read_text())
    assert receipt['authorization_sha256']==digest(BASE/'AUTHORIZATION.json')
    dump(OUT/'worker_invocation.json',{'pid':os.getpid(),'authorization_sha256':receipt['authorization_sha256']})
    deadline=receipt['deadline_monotonic']
    def budget():
        assert time.monotonic()<deadline, '10 minute deadline'
    native=Path(old['native_path'])
    for item in old['files']:
        budget();p=native/item['name']
        assert p.stat().st_size==item['bytes'] and digest(p)==item['sha256']
    dump(OUT/'native_verified.json',{'files':old['files']})
    versions={p:importlib.metadata.version(p) for p in old['versions']}
    assert versions==old['versions']
    assert os.environ.get('PYTORCH_ALLOC_CONF') is None
    snap=host_snapshot();dump(OUT/'before_model_admission.json',snap)
    assert headroom_gib(snap)>=12
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
        HF_HUB_DISABLE_TELEMETRY='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from peft.utils.save_and_load import set_peft_model_state_dict
    import harness_rsi_4060_smoke as original
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    assert torch.cuda.is_available()
    dump(OUT/'environment.json',{'versions':versions,'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,
        'nondeterminism':'Original SDPA backward deterministic warn_only; no kernel replacement'})
    budget();COUNTS['model_load_attempts']+=1;event('model_load_started')
    model,tokenizer=original.init_model(str(native),8,None)
    COUNTS['model_loads']+=1;event('model_loaded')
    adapter=ROOT/plan['adapter_path']
    budget();COUNTS['adapter_load_attempts']+=1;event('adapter_load_started')
    state=load_file(str(adapter/'adapter_model.safetensors'),device='cpu')
    loaded=set_peft_model_state_dict(model,state,adapter_name='default')
    assert not loaded.unexpected_keys
    assert not any('lora_' in key for key in loaded.missing_keys)
    del state,loaded
    COUNTS['adapter_loads']+=1
    params=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
    assert sum(p.numel() for _,p in params)==1605632
    assert all(p.is_cuda for p in model.parameters()) and model.is_loaded_in_4bit
    def parameter_hash():
        h=hashlib.sha256()
        for _,p in params: h.update(p.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()
    start_hash=parameter_hash()
    assert start_hash==plan['expected_adapter_parameter_hash'], 'Saved parameter hash mismatch'
    event('adapter_loaded_and_hash_verified',parameter_hash=start_hash)
    ids=original.action_ids(tokenizer);assert ids==[15,16]
    states=[(0,0),(0,1),(1,0),(1,1)]
    pairs=[(s,j) for s in states for j in (0,1)]
    lengths=[int(tokenizer.apply_chat_template([{'role':'user','content':original.prompt(s,j)}],tokenize=True,
        add_generation_prompt=True,enable_thinking=False,return_tensors='pt').shape[-1]) for s,j in pairs]
    assert sum(lengths)*2==1176 and max(lengths)<=256
    saved=json.loads((adapter.parent/'summary.json').read_text())['final']
    expected=[r['probabilities'][j] for r in saved['states'] for j in (0,1)]
    def model_pre_hook(_model,args):
        assert COUNTS['top_level_forward_calls']<16
        COUNTS['top_level_forward_calls']+=1
    handle=model.register_forward_pre_hook(model_pre_hook)
    probs=[]
    model.eval()
    for i,(s,j) in enumerate(pairs):
        budget();assert COUNTS['no_grad_forward_attempts']<8
        COUNTS['no_grad_forward_attempts']+=1;event('no_grad_forward_started',pair=i)
        with torch.no_grad():
            logits=original.choice_logits(model,tokenizer,s,j,ids)
            p=logits.double().softmax(-1).cpu().tolist()
        COUNTS['no_grad_forwards']+=1;COUNTS['input_tokens']+=lengths[i]
        err=max(abs(a-b) for a,b in zip(p,expected[i]))
        event('no_grad_forward_completed',pair=i,probabilities=p,max_difference=err)
        assert err<=1e-5
        probs.append(p)
    labels=[(s[0]^s[1],1-s[1])[j] for s,j in pairs]
    q=[p[label] for p,label in zip(probs,labels)]
    J=sum(.7*(q[i]+q[i+1])-.7+.25*q[i]*q[i+1] for i in range(0,8,2))/4
    assert abs(J-saved['J'])<=1e-5
    dump(OUT/'reproduction.json',{'probabilities':probs,'correct_probabilities':q,'J':J,'saved_J':saved['J'],
        'max_probability_difference':max(abs(a-b) for p,e in zip(probs,expected) for a,b in zip(p,e)),
        'parameter_hash':start_hash,'prompt_lengths':lengths})
    del logits
    G=np.empty((8,1605632),dtype=np.float32)
    assert G.nbytes<64*1024**2
    grad_meta=[]
    model.train()
    for i,(s,j) in enumerate(pairs):
        budget();model.zero_grad(set_to_none=True)
        assert COUNTS['grad_forward_attempts']<8
        COUNTS['grad_forward_attempts']+=1;event('grad_forward_started',pair=i)
        logits=original.choice_logits(model,tokenizer,s,j,ids)
        actual=logits.detach().double().softmax(-1).cpu().tolist()
        COUNTS['grad_forwards']+=1;COUNTS['input_tokens']+=lengths[i]
        error=max(abs(a-b) for a,b in zip(actual,probs[i]))
        event('grad_forward_completed',pair=i,probabilities=actual,max_difference=error)
        assert error<=1e-5
        margin=logits[labels[i]]-logits[1-labels[i]]
        assert bool(torch.isfinite(margin))
        budget();assert COUNTS['backward_attempts']<8
        COUNTS['backward_attempts']+=1;event('backward_started',pair=i)
        margin.backward();torch.cuda.synchronize();COUNTS['backwards']+=1
        offset=0;missing=[]
        for name,p in params:
            n=p.numel()
            if p.grad is None:
                G[i,offset:offset+n]=0;missing.append(name)
            else:
                block=p.grad.detach().float().cpu().numpy().reshape(-1)
                assert np.isfinite(block).all()
                G[i,offset:offset+n]=block
                del block
            offset+=n
        assert offset==G.shape[1] and bool(np.any(G[i]!=0))
        grad_meta.append({'pair':i,'state':s,'component':j,'margin':float(margin.detach()),'missing_gradients':missing})
        event('backward_completed',**grad_meta[-1])
        del margin,logits
    model.zero_grad(set_to_none=True)
    end_hash=parameter_hash();assert start_hash==end_hash
    handle.remove()
    dump(OUT/'parameter_invariance.json',{'before':start_hash,'after':end_hash,'equal':True,'optimizer_updates':0})
    w={name:np.asarray(v,dtype=np.float64) for name,v in weights(q).items()}
    K=np.zeros((8,8),dtype=np.float64)
    direct={name:0. for name in w}
    peak_managed=G.nbytes
    for start in range(0,G.shape[1],65536):
        budget()
        block=G[:,start:start+65536].astype(np.float64)
        K+=block@block.T
        for name,v in w.items():
            d=v@block;direct[name]+=float(d@d)
            peak_managed=max(peak_managed,G.nbytes+block.nbytes+d.nbytes+K.nbytes+sum(t.nbytes for t in w.values()))
            assert peak_managed<256*1024**2
            del d
        del block
    assert np.isfinite(K).all() and np.all(np.diag(K)>0)
    symmetry=float(np.max(np.abs(K-K.T))/max(float(np.max(np.abs(K))),1e-30))
    assert symmetry<=1e-10
    projections={}
    for name,v in w.items():
        pred=project(K.tolist(),v.tolist())
        err=abs(direct[name]-pred['direction_norm']**2)/max(abs(direct[name]),1e-30)
        assert err<=1e-8
        pred.update(direct_direction_norm_squared=direct[name],direct_gram_relative_error=err)
        projections[name]=pred
    norms=np.sqrt(np.diag(K));cos=K/np.outer(norms,norms)
    budget()
    with (OUT/'gradients.npy').open('xb') as f: np.save(f,G,allow_pickle=False)
    assert (OUT/'gradients.npy').stat().st_size<=64*1024**2
    dump(OUT/'gradient_layout.json',{'parameters':[{'name':n,'shape':list(p.shape),'numel':p.numel()} for n,p in params],
        'pairs':grad_meta,'dtype':'float32','shape':list(G.shape),'sha256':digest(OUT/'gradients.npy')})
    assert COUNTS['top_level_forward_calls']==16 and COUNTS['backwards']==8 and COUNTS['input_tokens']==1176
    dump(OUT/'result.json',{'status':'PASS_ENDPOINT_GEOMETRY','accounting':COUNTS,'gram':K.tolist(),
        'gradient_norms':norms.tolist(),'gradient_cosines':cos.tolist(),'projections':projections,
        'gram_relative_symmetry_error':symmetry,'peak_managed_cpu_array_bytes':peak_managed,
        'gradient_file_bytes':(OUT/'gradients.npy').stat().st_size,'parameter_hash_unchanged':True,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'limitations':'One fixed endpoint, local raw-gradient geometry; not historical AdamW or finite-step response. Layer recomputation is included in backward, not an extra pair query.'})
    event('completed')
    print('PASS endpoint: 16 forwards / 8 backwards / 0 updates',flush=True)

if __name__=='__main__':
    try: main()
    except BaseException:
        dump(OUT/'failure.json',{'traceback':traceback.format_exc(),'accounting':COUNTS,'retry':False})
        raise
