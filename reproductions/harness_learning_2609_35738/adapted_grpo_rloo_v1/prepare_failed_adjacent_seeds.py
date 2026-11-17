"""Freeze generated substitute slices and configuration; no model loading."""
import importlib.metadata,json,os,pathlib,subprocess,sys
from common import B,ROOT,UP,PY,dump,sha,digest

def main():
    if (B/'CONFIG.json').exists():raise RuntimeError('Preparation already frozen')
    os.environ.update(HARNESS_CONTEXT_V3='1',HARNESS_PROMPT_PROFILE='pinned_v1',HARNESS_EVIDENCE_INCLUDE_QUESTIONS='1',
                      HARNESS_EDIT_STRIP_THINK='0',HARNESS_EDIT_DEDUP_BLOCKS='0',HE_RL_REWARD_SHAPING='1',HE_RL_REWARD_W_TIMEOUT='0')
    import reasoning_gym
    from harness_evolve.utils import rg_patches
    rg_patches.apply()
    data={};seen=set()
    for family in ('maze','count_primes'):
        data[family]={}
        for split,seed in [('feedback',2026111701),('train_reward',2026111702),('heldout',2026111703)]:
            if family=='count_primes' and split=='train_reward':continue
            ds=reasoning_gym.create_dataset(family,size=2,seed=seed);entries=[ds[i] for i in range(2)]
            for e in entries:
                q=digest(e['question'])
                if q in seen:raise RuntimeError('Question overlap across frozen splits')
                seen.add(q)
            data[family][split]={'seed':seed,'entries':entries}
    dump(B/'DATA.json',data)
    spec=json.loads((ROOT/'bottleneck_diagnostics/dual_executor64_resume_20261117_v2/MODEL_SPEC.json').read_text())
    for package,v in spec['versions'].items():
        if importlib.metadata.version(package)!=v:raise RuntimeError('Model dependency mismatch: '+package)
    dump(B/'MODEL_SPEC.json',spec)
    p=subprocess.run([str(PY),str(UP/'scripts/checks/verify_grader_tree.py'),'--rg-root',str(B/'vendor/reasoning-gym')],capture_output=True,text=True,timeout=30)
    (B/'OFFICIAL_GRADER_CHECK.log').write_text(p.stdout+p.stderr)
    if p.returncode:raise RuntimeError('Official grader check failed')
    cfg={'kind':'RESOURCE_ADAPTED_BASE_TO_RL_NOT_ORIGINAL_SFT_REPRODUCTION','seed':42,
         'upstream_commit':'13946cdeb24057cb3fcdb95c62c6faec642679c7','reasoning_gym_commit':'21e6d2a9a581b3e11aafe711abfd37402f8482d5',
         'grader_sha16':'f953b6aa3fcc3a63','data_sha256':sha(B/'DATA.json'),'model_spec_sha256':sha(B/'MODEL_SPEC.json'),
         'training_family':'maze','ood_family':'count_primes','methods':['grpo','rloo'],'K':4,'groups_per_method':1,
         'optimizer':{'lr':1e-6,'weight_decay':0.,'betas':[.9,.999],'eps':1e-8,'max_grad_norm':1.},
         'lora':{'r':8,'alpha':16,'target_modules':['q_proj','v_proj'],'dropout':0.,'fresh':True,'dtype':'float32'},
         'sampling':{'temperature':.6,'top_p':.95,'top_k':20,'likelihood':'recorded support normalized'},
         'caps':{'model_loads':1,'wall_seconds':3600,'proposer_requests':24,'solver_requests':60,'task_executions':60,
                 'new_tokens':41472,'teacher_forwards':20,'backwards':12,'updates':2,'prompt_tokens':6144,'proposer_new_tokens':768,'solver_new_tokens':384},
         'host_admission_commit_free_GiB':12,'gpu_admission_free_MiB':4096,'runtime_commit_stop_GiB':4,
         'plan_sha256':sha(B/'PLAN.md'),'reward':'official ladder defaults; task score reported separately',
         'prompt_environment':{k:os.environ[k] for k in ('HARNESS_CONTEXT_V3','HARNESS_PROMPT_PROFILE','HARNESS_EVIDENCE_INCLUDE_QUESTIONS','HARNESS_EDIT_STRIP_THINK','HARNESS_EDIT_DEDUP_BLOCKS','HE_RL_REWARD_SHAPING','HE_RL_REWARD_W_TIMEOUT')}}
    dump(B/'CONFIG.json',cfg)
    print('Frozen 10 generated entries; official data substitute is explicit. No model loaded.')

if __name__=='__main__':main()
