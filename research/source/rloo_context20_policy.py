"""Sample a verifiable fixed-shape causal policy using a cached draft for speed."""
import math

from objectives import advantages, sampling_support
from train_group import teacher_logps
from rloo20_policy import draw as old_draw, seal
from rloo24_data import K, OUTPUT, OLD
from common import dump, read, sha

TEMPERATURE, TOP_K, TOP_P = .6, 20, .95
BLOCK = 24
LOGP_LIMIT = .02


def distribute(logits):
    # Order the retained IDs, rather than top-k ranks, for common-random-number verification.
    support=sampling_support(logits,TEMPERATURE,TOP_K,TOP_P).sort().values
    logps=(logits.float()[support]/TEMPERATURE).log_softmax(-1)
    return support,logps


def take(torch, support, logps, uniform):
    values=logps.exp().cumsum(0)
    where=min(int(torch.searchsorted(values,uniform)),support.numel()-1)
    return int(support[where]),float(logps[where])


def states(engine, prompt, completion):
    engine.roles.check()
    causal=engine.model.get_base_model()
    width=len(prompt)+OUTPUT-1
    ids=prompt+completion[:OUTPUT-1]
    assert 0<len(prompt)<=engine.caps['prompt_tokens'] and len(ids)<=width
    padded=ids+[engine.pad_id]*(width-len(ids))
    inp=engine.torch.tensor([padded],device='cuda',dtype=engine.torch.long)
    z=causal.model(input_ids=inp,use_cache=False,return_dict=True).last_hidden_state
    return z[0,len(prompt)-1:],causal.lm_head


def draft(engine, prefix, uniforms, budget):
    count=min(len(uniforms),budget)
    past=None
    out=[]
    for i in range(count):
        engine.add('root_forwards')
        fed=prefix if i==0 else [out[-1]]
        pred=engine.model(input_ids=engine.torch.tensor([fed],device='cuda'),past_key_values=past,
                          use_cache=True,return_dict=True,logits_to_keep=1)
        past=pred.past_key_values
        support,p=distribute(pred.logits[0,-1])
        token,_=take(engine.torch,support,p,uniforms[i])
        out.append(token)
        if token in engine.eos:
            break
    return out


def draw(engine, messages, seed, name):
    torch=engine.torch
    ids=engine.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
    if not ids or len(ids)>engine.caps['prompt_tokens']:
        raise RuntimeError('Fixed prompt limit')
    engine.add('proposer_requests')
    rng=torch.Generator(device='cpu').manual_seed(seed)
    uniforms=torch.rand(OUTPUT,generator=rng,device='cpu').to('cuda')
    tokens, supports, logps = [], [], []
    drafted, verified, block_width = 0, 0, BLOCK
    with engine.roles.use('proposer',grad=False), torch.inference_mode():
        while len(tokens)<OUTPUT and (not tokens or tokens[-1] not in engine.eos):
            start=len(tokens)
            proposal=draft(engine,ids+tokens,uniforms[start:start+block_width],2*OUTPUT-drafted)
            drafted+=len(proposal)
            # For position j only the verified prefix through j-1 is causal.
            # Stop reading the speculative path at its first disagreement.
            engine.add('root_forwards')
            verified+=1
            hidden,project=states(engine,ids,tokens+proposal)
            for j in range(len(proposal) or 1):
                support,dist=distribute(project(hidden[start+j]))
                token,logp=take(torch,support,dist,uniforms[start+j])
                engine.add('new_tokens')
                tokens.append(token)
                supports.append(support.tolist())
                logps.append(logp)
                if token in engine.eos or (proposal and token!=proposal[j]):
                    if j < len(proposal)//3:
                        block_width=max(6,block_width//2)
                    break
            else:
                block_width=min(BLOCK,block_width+4)
    assert len(tokens)<=OUTPUT and all(map(math.isfinite,logps))
    assert drafted<=2*OUTPUT and verified<=OUTPUT
    return {'key':name,'messages':messages,'seed':seed,'prompt_ids':ids,'completion_ids':tokens,
            'supports':supports,'sampled_logps':logps,'truncated':tokens[-1] not in engine.eos,
            'draft_forwards':drafted,'verification_passes':verified,
            'text':engine.tokenizer.decode(tokens,skip_special_tokens=True)}


def aligned(engine,row):
    from torch.utils.checkpoint import checkpoint

    torch=engine.torch
    engine.add('teacher_forwards')
    z,head=states(engine,row.prompt_ids,row.completion_ids)
    result=[]
    for i,(token,old_support) in enumerate(zip(row.completion_ids,row.supports,strict=True)):
        def project(h, token=token, old_support=old_support):
            support,p=distribute(head(h))
            if support.tolist()!=old_support:
                raise RuntimeError('Verified-target nucleus membership changed on replay')
            return p[(support==token).nonzero().item()]
        result.append(checkpoint(project,z[i],use_reentrant=False) if torch.is_grad_enabled() else project(z[i]))
    replay=torch.stack(result)
    error=(replay.detach()-torch.tensor(row.old_logps,device='cuda')).abs()
    receipt={'max_abs':float(error.max()),'mean_abs':float(error.mean()),'support_matches':len(result)}
    if not bool(torch.isfinite(replay).all()) or receipt['max_abs']>LOGP_LIMIT:
        raise RuntimeError(f'Verified fixed-shape logprob mismatch: {receipt}')
    return replay,receipt


def update(engine,optimizer,rollouts,audit,diagnostic=False):
    t=engine.torch
    identity=engine.adapter_sha()
    assert diagnostic or len(rollouts)==K
    assert len({tuple(r.prompt_ids) for r in rollouts})==1
    for row in rollouts:
        row.verify(identity)
    gains=advantages([r.reward for r in rollouts],'rloo') if not diagnostic else None
    audit.update(advantage=None if diagnostic else gains.tolist(),
                 nonzero_advantage=None if diagnostic else int(t.count_nonzero(gains)),
                 logprob_checks=[],updated=False,gradient_norm=0.,weight_delta_l2=0.)
    if not diagnostic and not audit['nonzero_advantage']:
        return
    optimizer.zero_grad(set_to_none=True)
    old=[p.detach().clone() for p in engine.params] if not diagnostic else []
    with engine.roles.use('proposer',grad=True):
        loss=0.
        for i,row in enumerate(rollouts):
            scored,checks=aligned(engine,row)
            audit['logprob_checks'].append(checks)
            if not diagnostic and float(gains[i])==0:
                continue
            term=-scored.mean() if diagnostic else -scored.sum()*(float(gains[i])/K)
            if not bool(t.isfinite(term)):
                raise RuntimeError('Nonfinite RLOO loss')
            engine.add('backwards')
            term.backward()
            loss+=float(term.detach())
        if not all(p.grad is not None and bool(t.isfinite(p.grad).all()) for p in engine.params):
            raise RuntimeError('Missing or nonfinite LoRA gradient')
        grad=t.nn.utils.clip_grad_norm_(engine.params,1.,error_if_nonfinite=True)
        audit.update(gradient_norm=float(grad),loss=loss)
        if float(grad)>0 and not diagnostic:
            engine.guard()
            if engine.count['updates']>=engine.caps['updates']:
                raise RuntimeError('Update cap')
            optimizer.step()
            delta=math.sqrt(sum(float((p.detach()-x).square().sum()) for p,x in zip(engine.params,old,strict=True)))
            if not math.isfinite(delta) or delta<=0 or not all(bool(t.isfinite(p).all()) for p in engine.params):
                with t.no_grad():
                    for p,x in zip(engine.params,old,strict=True):
                        p.copy_(x)
                raise RuntimeError('Unchanged or invalid optimizer result')
            assert engine.adapter_sha()!=identity
            engine.add('updates')
            audit.update(updated=True,weight_delta_l2=delta)
        elif diagnostic and float(grad)<=0:
            raise RuntimeError('No real diagnostic gradient')
    optimizer.zero_grad(set_to_none=True)
    if diagnostic:
        assert engine.adapter_sha()==identity


def diagnose_old(engine, out):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    torch=engine.torch
    h5=engine.adapter_sha()
    initial={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(engine.model).items()}
    folder=OLD/'execution/checkpoints/update-02'
    state=read(folder/'STATE.json')
    file=folder/'adapter/adapter_model.safetensors'
    assert sha(file)==state['files']['adapter/adapter_model.safetensors']
    set_peft_model_state_dict(engine.model,load_file(file,device='cpu'))
    engine.roles.freeze()
    assert engine.adapter_sha()==state['adapter']
    prior=read(OLD/'execution/attempts/attempt-07/candidate_2_GEN.json')
    try:
        old_draw(engine,prior['messages'],prior['seed'],'archived_replay',replay=prior)
        row=seal(prior,0.,engine.adapter_sha())
        with engine.roles.use('proposer',grad=False),torch.inference_mode():
            teacher=teacher_logps(engine.model,row,check_support=False,temperature=TEMPERATURE)
            delta=(teacher-torch.tensor(row.old_logps,device='cuda')).abs()
            index=int(delta.argmax())
            engine.add('root_forwards')
            complete,head=states(engine,row.prompt_ids,row.completion_ids)
            verify=[]
            for i in sorted({0,index,max(0,index-1),len(row.completion_ids)-1}):
                engine.add('root_forwards')
                prefix,project=states(engine,row.prompt_ids,row.completion_ids[:i])
                left,ll=distribute(head(complete[i]))
                right,rl=distribute(project(prefix[i]))
                assert left.tolist()==right.tolist()
                error=float((ll-rl).abs().max())
                assert error<=LOGP_LIMIT
                verify.append({'position':i,'support':len(left),'max_logp_error':error})
        receipt={'old_checkpoint':state['adapter'],'source_token_count':len(row.completion_ids),
                 'old_exact_incremental_replay':True,'old_teacher_max_error':float(delta.max()),
                 'old_teacher_mean_error':float(delta.mean()),'old_peak_token_index':index,
                 'old_peak_token_id':row.completion_ids[index],
                 'new_target_suffix_invariance':verify}
        dump(out/'OLD_ATTEMPT07.json',receipt)
    finally:
        set_peft_model_state_dict(engine.model,initial)
        engine.roles.freeze()
        assert engine.adapter_sha()==h5
