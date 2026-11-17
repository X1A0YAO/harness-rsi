"""Audit saved adapters/cache/code only; no model initialization or generation."""
import ast,dataclasses,json,os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import B,UP,read,dump,digest

def skeleton(code):
    class StripStrings(ast.NodeTransformer):
        def visit_Constant(self,node):
            return ast.copy_location(ast.Constant(value='<STRING>'),node) if isinstance(node.value,str) else node
    return ast.dump(StripStrings().visit(ast.parse(code)))

def main():
    out=B/'real_execution';parent=(UP/'harness_evolve/seeds/reasoning_gym_baseline.py').read_text()
    candidates=[]
    for p in sorted(out.glob('*_candidate.json')):
        r=read(p);code=r['code'];item={k:r[k] for k in ('key','family','status','reward','solver_score','truncated','program_ast_changed')}
        if code is not None:
            try:
                tree=ast.parse(code)
                item.update(string_erased_ast_equals_parent=skeleton(code)==skeleton(parent),
                     functions=[n.name for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))],
                     call_names=[n.func.id if isinstance(n.func,ast.Name) else n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,(ast.Name,ast.Attribute))],
                     imports=[n.module if isinstance(n,ast.ImportFrom) else ','.join(x.name for x in n.names) for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))])
            except SyntaxError:item['syntax_invalid']=True
        item['manifest_failure_patterns']=[c.get('failure_pattern','') for c in (r.get('manifest') or {}).get('changes',[])]
        candidates.append(item)
    g=read(out/'grpo_ROLLOUT_CACHE.json');r=read(out/'rloo_ROLLOUT_CACHE.json')
    paired={'complete_saved_cache_equal':g==r,'candidate_reward_equal':[x['reward']==y['reward'] for x,y in zip(g,r)],
            'completion_ids_equal':[x['completion_ids']==y['completion_ids'] for x,y in zip(g,r)],
            'behavior_logps_equal':[x['old_logps']==y['old_logps'] for x,y in zip(g,r)],
            'same_base_sampler_context':[x['policy_context_sha256']==y['policy_context_sha256'] for x,y in zip(g,r)],
            'group_advantages':{m:read(out/(m+'_TRAINING.json'))['advantages'] for m in ('grpo','rloo')}}
    feedback={family:read(out/('feedback_'+family+'_scores.json')) for family in ('maze','count_primes')}
    # Raw tensor reads on CPU; no AutoModel/PEFT initialization, no CUDA.
    import torch
    torch.set_num_threads(1)
    initial=torch.load(out/'initial_fresh_adapter.pt',map_location='cpu',weights_only=True)
    weights={}
    for method in ('grpo','rloo'):
        obj=torch.load(out/(method+'_terminal_adapter_optimizer.pt'),map_location='cpu',weights_only=True)
        values=obj['adapter'];opt=obj['optimizer']
        weights[method]={'tensor_count':len(values),'all_tensor_bytes_equal_initial':len(values)==len(initial) and all(torch.equal(x,y) for x,y in zip(initial,values)),
                         'optimizer_state_entries':len(opt['state']),'finite':all(bool(torch.isfinite(x).all()) for x in values),
                         'actual_update_flag':obj['summary']['updated']}
    data={'candidates':candidates,'paired_cache':paired,'weights':weights,
          'feedback_tagged_counts':{f:{'tagged':sum(x['tagged'] for x in v['per_item']),'n':v['n_total']} for f,v in feedback.items()},
          'cuda_initialized':torch.cuda.is_initialized(),'additional_model_loads':0,'additional_model_requests':0,'additional_updates':0,
          'wilson95_n2':{'zero_success':[0.0,0.6576197724933469],'two_success':[0.34238022750665303,1.0]},
          'uncertainty_scope':'Per-family descriptive Wilson intervals assume iid tasks; no CI computed by treating candidates on repeated same questions as independent.'}
    if torch.cuda.is_initialized() or not all(v['all_tensor_bytes_equal_initial'] and v['optimizer_state_entries']==0 for v in weights.values()):raise RuntimeError('Unexpected nonzero-update evidence')
    dump(B/'FORENSIC_RESULTS.json',data)
    print(json.dumps({k:v for k,v in data.items() if k!='candidates'},indent=2))

if __name__=='__main__':main()
