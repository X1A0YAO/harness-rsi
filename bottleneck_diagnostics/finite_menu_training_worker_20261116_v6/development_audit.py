"""Compare actually executed development cells; never fill missing cells from history."""
import csv
import json
from pathlib import Path
from fm_common import B, ROOT, read, save

def main():
    assert (B/'ANALYSIS.json').exists()
    cells={}
    for p in sorted((B/'real_execution').glob('pipeline_*.json')):
        r=read(p)
        if r['purpose'] not in ('train_parent','train_reward'): continue
        action=(r['operations']['draft_instruction'],r['operations']['review_instruction'])
        key=(r['task_id'],action)
        value={'correct':int(r['score']['correct']),'strict':bool(r['score']['strict']),
               'draft_ids':r['draft']['generated_ids'],'review_ids':r['review']['generated_ids']}
        if key in cells:
            assert cells[key]['value']==value, 'Frozen deterministic repeated cell differs'
            cells[key]['pipelines'].append(r['pipeline'])
        else:cells[key]={'value':value,'pipelines':[r['pipeline']]}
    rows=[{'task_id':k,'draft':act[0],'review':act[1],
           'correct':v['value']['correct'],'strict':v['value']['strict'],
           'fresh_executions':len(v['pipelines']),'pipelines':v['pipelines']}
           for (k,act),v in sorted(cells.items())]
    bytask=[]
    for task in sorted({r['task_id'] for r in rows}):
        rs=[r for r in rows if r['task_id']==task]
        bytask.append({'task_id':task,'observed_cells':len(rs),'missing_cells':9-len(rs),
           'observed_reward_values':sorted({r['correct'] for r in rs}),
           'observed_strict_values':sorted({r['strict'] for r in rs}),
           'variation_observed':len({r['correct'] for r in rs})>1,
           'flatness_proven_over_all_nine':len(rs)==9 and len({r['correct'] for r in rs})==1})
    save(B/'DEVELOPMENT_CELLS.json',{'cells':rows,'tasks':bytask,
          'same_action_repeated_output_ids_identical':True,'missing_cells_not_imputed':True,
          'no_new_model_calls':True,'training_distribution_selected_from_old_development_evidence':True})
    with (B/'DEVELOPMENT_CELLS.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['task_id']);w.writeheader();w.writerows(rows)
    print(json.dumps(bytask))

if __name__=='__main__':main()
