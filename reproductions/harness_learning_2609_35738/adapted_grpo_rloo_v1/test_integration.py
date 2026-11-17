import dataclasses,json,os,pathlib,subprocess,sys,tempfile,time
os.environ['CUDA_VISIBLE_DEVICES']=''
import pytest
from common import B,UP,read,digest
from experiment import realise,messages,candidate
from executor import execute,evaluate
os.environ.update(read(B/'CONFIG.json')['prompt_environment'])

PARENT=(UP/'harness_evolve/seeds/reasoning_gym_baseline.py').read_text()
MANIFEST='===CHANGE_MANIFEST===\n'+json.dumps({'changes':[{'id':'c1','description':'Tighten final answer guidance','predicted_fixes':[],'risk_tasks':[]}]})
PATCH='<<<<<<< SEARCH\nOutput only the answer in the requested format, no extra commentary.\n=======\nOutput only the answer in the requested format; verify the final result.\n>>>>>>> REPLACE\n'+MANIFEST

@pytest.mark.parametrize('text,status',[
    ('missing manifest','parse_err'),
    ('===CHANGE_MANIFEST===\n{"changes":[]}','ok'),
    (PATCH.replace('Output only the answer in the requested format, no extra commentary.','UNKNOWN SEARCH'),'patch_err'),
    (PATCH.replace(MANIFEST,'===CHANGE_MANIFEST===\n{"changes":[]}'),'mismatch'),
    (MANIFEST,'mismatch'),(PATCH,'ok')])
def test_official_parser(text,status):
    p,s,_=realise(text,PARENT);assert s==status
    if text==PATCH:assert p.candidate_code!=PARENT and not p.explicit_noop

@pytest.mark.parametrize('status,score,errors,total,expected',[
    ('no_code',0,0,0,0),('parse_err',0,0,0,0),('static_reject',0,0,0,0),
    ('patch_err',0,0,0,.03),('mismatch',0,0,0,.03),('load_err',0,2,2,.05),
    ('all_failed',0,2,2,.15),('ok',0,0,2,.3),('ok',.5,0,2,.8),('ok',1,0,2,1.3),('ok',.5,1,2,.725)])
def test_official_reward_branches(status,score,errors,total,expected):
    from he_rl.reward.episode import ladder_reward
    assert ladder_reward(status,score,n_err=errors,n_total=total)==pytest.approx(expected)

@pytest.mark.parametrize('code',[
    "async def solve(:\n pass",PARENT+'\nf=open("private")\n',
    PARENT+'\nimport subprocess\n',PARENT+'\nimport reasoning_gym\n'])
def test_static_failures(code):
    from he_rl.reward.validity import static_check
    valid,status,_=static_check(code,parent_code=PARENT);assert not valid and status=='static_reject'

class MockEngine:
    def __init__(self,content='<answer>2</answer>'):self.content=content;self.requests=[];self.tasks=[]
    def guard(self):pass
    def task(self,key):self.tasks.append(key)
    def solver(self,messages,kw,seed,key):
        self.requests.append({'messages':messages,'kwargs':kw,'seed':seed,'key':key})
        return self.content

def test_real_child_with_official_seed_and_patch(tmp_path):
    model=MockEngine();p,status,_=realise(PATCH,PARENT);assert status=='ok'
    for i,code in enumerate((PARENT,p.candidate_code)):
        r=execute(code,'Public test question only',model,42,tmp_path,f'child_{i}',timeout=10)
        assert r['status']=='ok' and r['result']['answer']=='<answer>2</answer>'
    assert len(model.requests)==2 and len(model.tasks)==2
    assert all(set(r)=={'messages','kwargs','seed','key'} for r in model.requests)
    # Real patch changes the system message reaching the local frozen Solver interface.
    assert model.requests[0]['messages'][0]['content']!=model.requests[1]['messages'][0]['content']

@pytest.mark.parametrize('code,status',[
    ('x=1','load_err'),
    ('async def solve(model,question,**kwargs):\n    raise ValueError("candidate test")','runtime_err'),
    ('async def solve(model,question,**kwargs):\n    return {"answer":"<answer>wrong</answer>"}','ok')])
def test_child_failure_status(tmp_path,code,status):
    r=execute(code,'no private labels',MockEngine(),42,tmp_path,'failure_'+status,timeout=10)
    assert r['status']==status

def test_runnable_is_not_correctness(tmp_path):
    import reasoning_gym
    from fixed_tools import MAZE,COUNT_PRIMES
    from harness_evolve.utils import rg_patches
    rg_patches.apply()
    for family,code in [('maze',MAZE),('count_primes',COUNT_PRIMES)]:
        ds=reasoning_gym.create_dataset(family,seed=2026111901,size=2);entries=[ds[i] for i in range(2)]
        wrong=evaluate(PARENT,family,entries,MockEngine('<answer>INCORRECT</answer>'),tmp_path,'wrong_'+family,42)
        assert wrong['status']=='ok' and wrong['solver_score']==0 and wrong['n_err']==0
        engine=MockEngine();tool=evaluate(code,family,entries,engine,tmp_path,'fixed_'+family,42)
        assert tool['solver_score']==1 and not engine.requests

def test_frozen_data_and_prompt_boundary():
    data=read(B/'DATA.json');hashes=[]
    for family,groups in data.items():
        for split,group in groups.items():
            hashes.extend(digest(e['question']) for e in group['entries'])
    assert len(hashes)==10 and len(set(hashes))==10
    for family in data:
        entries=data[family]['feedback']['entries'];mock={'solver_score':0.,'per_item':[{'answer':'MODEL_OUTPUT','score':0}]*2}
        prompt=messages(family,PARENT,mock,entries);text=json.dumps(prompt)
        assert all(e['question'] in ''.join(x['content'] for x in prompt) for e in entries)
        assert all(e['question'] not in ''.join(x['content'] for x in prompt) for e in data[family]['heldout']['entries'])
        assert 'oracle' not in json.dumps(mock)

def test_no_cuda_initialisation_and_all_sources_compile():
    import torch
    assert not torch.cuda.is_initialized()
    files=list(B.glob('*.py'))+list(UP.rglob('*.py'))+list((B/'vendor/reasoning-gym/reasoning_gym').rglob('*.py'))
    for file in files:compile(file.read_text(),str(file),'exec')

def test_actual_shared_role_and_training_math():
    # Actual installed Torch/Transformers/PEFT on CPU, randomized tiny base only.
    from cpu_checks import NumericalChecks
    case=NumericalChecks('test_actual_peft_roles_and_updates_cpu')
    case.test_actual_peft_roles_and_updates_cpu()

def test_cache_binding_and_dropout_guards():
    import torch
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from peft import LoraConfig,get_peft_model
    from roles import Roles,policy_context,parameter_hash
    from train_group import Rollout,GroupTrainer
    m=get_peft_model(Qwen3ForCausalLM(Qwen3Config(vocab_size=16,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,attention_dropout=0.)),LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    roles=Roles(torch,m);trainer=GroupTrainer(m,roles,torch.optim.AdamW(roles.params,lr=1e-6))
    context=policy_context(torch,m);h=parameter_hash(torch,m,True)
    rows=[Rollout([1],[2],[[2]],[-.1],.3,h,False,policy_context_sha256=context).seal() for _ in range(4)]
    bad=[dataclasses.replace(r,policy_context_sha256='wrong',identity='').seal() for r in rows]
    with pytest.raises(RuntimeError,match='context mismatch'):trainer.update(bad,'rloo')
    bad=[dataclasses.replace(r,parameter_sha256='old',identity='').seal() for r in rows]
    with pytest.raises(RuntimeError,match='stale'):trainer.update(bad,'rloo')
    m.add_module('bad_dropout',torch.nn.Dropout(.1))
    with pytest.raises(RuntimeError,match='Dropout'):Roles(torch,m)

def test_real_experiment_orchestration_mocked_generation_zero_update(tmp_path):
    """Execute the REAL run() flow with explicit CPU generation doubles, no model evidence."""
    import torch
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from peft import LoraConfig,get_peft_model
    from roles import Roles,parameter_hash,policy_context
    from experiment import run
    class ScriptedCPU(MockEngine):
        def __init__(self):
            super().__init__('<answer>INCORRECT</answer>');self.torch=torch
            self.model=get_peft_model(Qwen3ForCausalLM(Qwen3Config(vocab_size=16,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8,attention_dropout=0.)),LoraConfig(r=2,lora_alpha=4,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
            self.roles=Roles(torch,self.model);self.params=self.roles.params
            self.initial=[p.detach().clone() for p in self.params];self.context_sha=policy_context(torch,self.model)
            self.count={k:0 for k in ('updates','task_executions','proposer_requests','solver_requests','teacher_forwards','backwards')}
        def add(self,key):self.count[key]+=1
        def task(self,key):self.add('task_executions');super().task(key)
        def solver(self,*args,**kwargs):self.add('solver_requests');return super().solver(*args,**kwargs)
        def adapter_sha(self):return parameter_hash(torch,self.model,True)
        def reset(self):
            with torch.no_grad():
                for p,x in zip(self.params,self.initial):p.copy_(x)
        def optimizer(self):return torch.optim.AdamW(self.params,lr=1e-6,weight_decay=0)
        def generate(self,prompt,role,seed,key):
            assert role=='proposer';self.add('proposer_requests')
            # Scripted policy is a deterministic singleton; it is not the tiny LM distribution.
            return {'text':PATCH,'prompt_ids':[1],'completion_ids':[2],'supports':[[2]],'old_logps':[0.],
                    'truncated':False,'parameter_sha256':self.adapter_sha(),'policy_context_sha256':self.context_sha}
    engine=ScriptedCPU();before=engine.adapter_sha();result=run(engine,tmp_path)
    assert result['stop']=='ALL_TRAINING_GROUPS_ZERO_ADVANTAGE_NO_LEARNING'
    assert result['training']['grpo']['rewards']==result['training']['rloo']['rewards']
    assert result['training']['grpo']['rewards']==pytest.approx([.3]*4,abs=1e-12)
    assert all(not v['updated'] for v in result['training'].values())
    assert engine.count['updates']==engine.count['teacher_forwards']==engine.count['backwards']==0
    assert engine.adapter_sha()==before and engine.count['task_executions']==40
    assert engine.count['proposer_requests']==12
    assert engine.count['solver_requests']==36 # 4 fixed-tool tasks make no Solver request
    assert not torch.cuda.is_initialized()
