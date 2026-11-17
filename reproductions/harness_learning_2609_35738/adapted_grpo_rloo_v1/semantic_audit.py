"""Post-hoc CPU attribution audit; never changes parser, rewards or saved results."""
import ast,json
from common import B,UP,read,dump

class PruneDirectDeadCode(ast.NodeTransformer):
    """Only statements after a direct unconditional return/raise in the same block."""
    def generic_visit(self,node):
        node=super().generic_visit(node)
        for field,value in ast.iter_fields(node):
            if isinstance(value,list) and value and all(isinstance(x,ast.stmt) for x in value):
                kept=[]
                for stmt in value:
                    kept.append(stmt)
                    if isinstance(stmt,(ast.Return,ast.Raise)):break
                setattr(node,field,kept)
        return node

def normalized(code):return ast.dump(PruneDirectDeadCode().visit(ast.parse(code)))

def main():
    out=B/'real_execution';parent=(UP/'harness_evolve/seeds/reasoning_gym_baseline.py').read_text();expected=normalized(parent)
    rows=[]
    for file in sorted(out.glob('*_candidate.json')):
        r=read(file);row={'key':r['key'],'family':r['family'],'status':r['status'],'code_exists':r['code'] is not None}
        if r['code'] is not None:
            try:
                tree=ast.parse(r['code']);raw=ast.dump(tree)
                row.update(raw_ast_changed=raw!=ast.dump(ast.parse(parent)),
                           reachable_ast_equal_parent=normalized(r['code'])==expected,
                           direct_dead_code_removed=normalized(r['code'])!=raw)
            except SyntaxError:row['syntax_error']=True
        if r['key'].startswith('untrained_') and r['status']=='ok':
            checks=[]
            for i in range(2):
                a=read(out/f'seed_heldout_{r["family"]}_{i}.json');c=read(out/f'{r["key"]}_{i}.json')
                ar=[e for e in a['events'] if e['kind']=='solver'];cr=[e for e in c['events'] if e['kind']=='solver']
                checks.append({'question_equal':a['public_input']['question']==c['public_input']['question'],
                               'Solver_requests_equal':ar==cr,
                               'answer_equal':a['verdict'].get('result',{}).get('answer')==c['verdict'].get('result',{}).get('answer')})
            row['observed_paired_trace_checks']=checks
        rows.append(row)
    valid=[r for r in rows if r['status']=='ok']
    result={'scope':'post-hoc direct-dead-code and saved trace audit; no full program equivalence theorem',
            'candidates':rows,'counts':{'total':len(rows),'runnable':len(valid),
                'runnable_reachable_ast_equal_parent':sum(r.get('reachable_ast_equal_parent',False) for r in valid),
                'runnable_direct_dead_code_removed':sum(r.get('direct_dead_code_removed',False) for r in valid)},
            'additional_model_loads':0,'additional_model_requests':0,'additional_updates':0,
            'raw_program_ast_changed_field_preserved':True,'original_rewards_preserved':True}
    dump(B/'SEMANTIC_AUDIT.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
