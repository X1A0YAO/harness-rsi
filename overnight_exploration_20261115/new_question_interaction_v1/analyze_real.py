"""Analyze only recorded real outputs; no new task scoring or model work."""
import csv,json,time
from night_common import B,CAPS,CONFIGS,read,sha,dump,digest,verify
def main():
 start=time.monotonic();verify();scope=read(B/'EXECUTION_SCOPE.json');worker=read(B/'real_execution/worker_summary.json')
 end=read(B/'REAL_EXIT.json');controller=read(B/'real_supervision/controller_summary.json');supervisor=read(B/'real_supervision/supervisor.json')
 if end['status']!='COMPLETE' or controller['status']!='COMPLETE' or supervisor['cleanup']['confirmed_no_live_owned'] is not True:
  raise RuntimeError('Cannot claim a complete controlled probe')
 if worker['mode']!='REAL' or worker['model_loads']!=1 or worker['Executor_requests']!=64 or worker['updates'] or worker['backwards'] or worker['source_scope_sha256']!=digest(scope):
  raise RuntimeError('Mode, counts or provenance')
 if worker['root_forward_attempts']!=worker['output_tokens'] or worker['root_fed_tokens']!=worker['input_tokens']+worker['output_tokens']-64:
  raise RuntimeError('Token/root conservation')
 flow=read(B/'real_execution/flow/summary.json');data=read(B/'DATA.json');gold=read(B/'GOLD.json');rows=flow['pipelines']
 if len(rows)!=32 or len({(p['task_id'],p['configuration']['id']) for p in rows})!=32:raise RuntimeError('Eight by four grid')
 tasks=[];duplicates=[];flat=[]
 for task in data['support']:
  ps={p['configuration']['id']:p for p in rows if p['task_id']==task['id']}
  r={c:int(p['review']['metric']['numeric_correct']) for c,p in ps.items()}
  s={c:int(p['review']['answer_interface']['accepted']) for c,p in ps.items()}
  baseline=r['D0R0'];target=r['D1R1']
  tasks.append({'task_id':task['id'],'question':task['question'],'gold':gold[task['id']],'correct':r,'strict':s,
    'review_effect_given_D0':r['D0R1']-r['D0R0'],'review_effect_given_D1':r['D1R1']-r['D1R0'],
    'interaction':r['D1R1']-r['D1R0']-r['D0R1']+r['D0R0'],
    'D1R1_rescue_vs_H0':target>baseline,'D1R1_regression_vs_H0':target<baseline,
    'category':'ALL_SUCCESS' if sum(r.values())==4 else ('ALL_FAILURE' if sum(r.values())==0 else 'MIXED')})
  for d in (0,1):
   a,b=ps[f'D{d}R0']['draft']['result'],ps[f'D{d}R1']['draft']['result']
   duplicates.append({'task_id':task['id'],'draft_d':d,'same_generated_ids':a['generated_ids']==b['generated_ids'],
     'same_text':a['text']==b['text']})
  for c,p in ps.items():
   row={'task_id':task['id'],'configuration':c,'pipeline':p['pipeline'],'draft_text':p['draft']['result']['text'],
      'review_text':p['review']['result']['text'],'strict':bool(s[c]),'correct':bool(r[c]),
      'strict_reason':p['review']['answer_interface']['reason'],'draft_finish':p['draft']['result']['finish_reason'],
      'review_finish':p['review']['result']['finish_reason'],'draft_new_tokens':len(p['draft']['result']['generated_ids']),
      'review_new_tokens':len(p['review']['result']['generated_ids']),
      'draft_literal_number_placeholder':'#### <number>' in p['draft']['result']['text'],
      'draft_receipt':p['draft']['receipt'],'review_receipt':p['review']['receipt']}
   flat.append(row)
 counts={c['id']:sum(t['correct'][c['id']] for t in tasks) for c in CONFIGS}
 strict={c['id']:sum(t['strict'][c['id']] for t in tasks) for c in CONFIGS}
 best=min(counts,key=lambda k:(-counts[k],next(c['index'] for c in CONFIGS if c['id']==k)))
 target={'rescues_vs_H0':sum(t['D1R1_rescue_vs_H0'] for t in tasks),'regressions_vs_H0':sum(t['D1R1_regression_vs_H0'] for t in tasks),
         'net_correct_vs_H0':counts['D1R1']-counts['D0R0'],'rescues_switch_R0_to_R1_at_D1':sum(t['review_effect_given_D1']>0 for t in tasks),
         'regressions_switch_R0_to_R1_at_D1':sum(t['review_effect_given_D1']<0 for t in tasks)}
 result={'status':'COMPLETE_NEW_TASK_INTERACTION_ANALYSIS','correct_counts':counts,'strict_counts':strict,'tasks':tasks,
   'D1R1_effects':target,'mean_interaction':sum(t['interaction'] for t in tasks)/8,
   'best_fixed_hindsight':best,'best_fixed_hindsight_mean':counts[best]/8,'H0_mean':counts['D0R0']/8,
   'per_question_hindsight_oracle_mean':sum(max(t['correct'].values()) for t in tasks)/8,
   'duplicate_draft_controls':duplicates,'all16_duplicate_draft_pairs_exact':all(t['same_generated_ids'] for t in duplicates),
   'all_observed_tasks_now_development_not_final_test':True,'illegal_final_outputs':[row for row in flat if not row['strict']],
   'draft_number_placeholder_count':sum(row['draft_literal_number_placeholder'] for row in flat),
   'draft_length_terminations':sum(row['draft_finish']=='length' for row in flat),'review_length_terminations':sum(row['review_finish']=='length' for row in flat),
   'worker':worker,'exit':end,'controller':controller,'actual_new_model_loads':1,'actual_new_Executor_requests':64,
   'actual_new_Proposer_requests':0,'actual_backwards':0,'updates':0,'paid_API_calls':0,'retries':0,
   'sources_sha256':{p:sha(B/p) for p in ('EXECUTION_SCOPE.json','IMPLEMENTATION.json','PLAN.md','DATA.json','GOLD.json','real_execution/flow/summary.json',
      'real_execution/worker_summary.json','REAL_EXIT.json','real_supervision/supervisor.json','real_supervision/controller_summary.json')},
   'analysis_seconds':time.monotonic()-start}
 dump(B/'ANALYSIS.json',result);dump(B/'GRID_TRACE_EXCERPTS.json',flat)
 with (B/'GRID_RESULTS.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
 print(json.dumps({'status':result['status'],'counts':counts,'strict':strict,'effects':target,
   'interaction':result['mean_interaction'],'oracle':result['per_question_hindsight_oracle_mean'],
   'all_duplicate_drafts_exact':result['all16_duplicate_draft_pairs_exact'],'illegal':len(result['illegal_final_outputs'])}))
if __name__=='__main__':main()
