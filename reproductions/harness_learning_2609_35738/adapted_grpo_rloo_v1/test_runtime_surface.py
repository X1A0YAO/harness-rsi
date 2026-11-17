import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import pytest
import torch
from objectives import sampling_support,sampled_logp
from train_group import Rollout,teacher_logps
from roles import Roles,policy_context,parameter_hash

def test_incremental_hf_cache_and_teacher_probabilities_cpu():
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from peft import LoraConfig,get_peft_model
    torch.set_num_threads(1);torch.manual_seed(42)
    model=get_peft_model(Qwen3ForCausalLM(Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,attention_dropout=0.)),LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    roles=Roles(torch,model);model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    row=Rollout([1,10,11],[],[],[],.3,parameter_hash(torch,model,True),False,policy_context_sha256=policy_context(torch,model))
    with roles.use('proposer'):
        past=None;ids=row.prompt_ids
        for i in range(3):
            out=model(input_ids=torch.tensor([ids]),past_key_values=past,use_cache=True,logits_to_keep=1,return_dict=True)
            logits=out.logits[0,-1];support=sampling_support(logits).tolist();token=support[i%len(support)]
            row.completion_ids.append(token);row.supports.append(support);row.old_logps.append(float(sampled_logp(logits,token,support)))
            ids=[token];past=out.past_key_values
    row.seal()
    with roles.use('proposer',grad=True):
        teacher=teacher_logps(model,row)
        torch.testing.assert_close(teacher.detach(),torch.tensor(row.old_logps),atol=1e-6,rtol=1e-6)
        teacher.sum().backward()
        assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in roles.params)
    assert not torch.cuda.is_initialized() and not any(p.requires_grad for p in model.parameters())

def test_exact_counter_cap_no_extra_request(tmp_path):
    from runtime import Engine
    e=object.__new__(Engine);e.guard=lambda:None;e.out=tmp_path;e.cfg={'caps':{'solver_requests':2}};e.count={'solver_requests':0}
    e.add('solver_requests');e.add('solver_requests')
    with pytest.raises(RuntimeError,match='Budget'):e.add('solver_requests')
    assert e.count['solver_requests']==2
