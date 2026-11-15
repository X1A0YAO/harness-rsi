"""Paired saved-output controls and semantic error cases; zero new task scores."""
from utility_common import B,read,dump,digest
def main():
    a=read(B/'ANALYSIS.json');flow=read(B/'real_execution/flow/summary.json');pipes=flow['pipelines'];data=read(B/'DATA.json');questions={r['id']:r['question'] for r in data['query']}
    def find(phase,key,config):return next(p for p in pipes if p['phase']==phase and p['task_id']==key and p['config']==config)
    controls=[]
    for task in data['support']:
        base=find('initial',task['id'],'H0')
        for c in ('C1','C2','C3'):
            other=find('initial',task['id'],c)
            controls.append({'phase':'support','task_id':task['id'],'config':c,
              'draft_exact_generated_IDs':base['draft']['result']['generated_ids']==other['draft']['result']['generated_ids'],
              'review_exact_generated_IDs':base['review']['result']['generated_ids']==other['review']['result']['generated_ids']})
    for task in data['query']:
        base=find('query',task['id'],'H0');other=find('query',task['id'],'H2')
        controls.append({'phase':'query','task_id':task['id'],'config':'H2','same_draft_operation':base['operations']['draft_instruction']==other['operations']['draft_instruction'],
          'draft_exact_generated_IDs':base['draft']['result']['generated_ids']==other['draft']['result']['generated_ids']})
    changed=[]
    for r in a['query_per_task']:
        for c in ('H1','H2'):
            x=r['H0'];y=r[c]
            if x['correct']==y['correct']:continue
            base=find('query',r['task_id'],'H0');other=find('query',r['task_id'],c)
            changed.append({'task_id':r['task_id'],'config':c,'question':questions[r['task_id']],'gold':r['gold'],
              'change':'rescue' if y['correct'] else 'regression','H0_final':x,'changed_final':y,
              'H0_draft':base['draft']['result']['text'],'changed_draft':other['draft']['result']['text'],
              'same_draft_generated_IDs':base['draft']['result']['generated_ids']==other['draft']['result']['generated_ids'],
              'regression_is_strict_numeric_error':x['correct'] and not y['correct'] and y['strict']})
    shifts={}
    for c,q in a['query'].items():
        s=a['support'][a['selection']['selected'] if c=='H2' else c];shifts[c]={'support_accuracy':s['correct']/8,'query_accuracy':q['correct']/16,'query_minus_support':q['correct']/16-s['correct']/8}
    result={'status':'PASS_SAVED_PAIRED_ERROR_RECOUNT','controls':controls,'all_recorded_duplicate_controls_exact':all(c['draft_exact_generated_IDs'] and c.get('review_exact_generated_IDs',True) for c in controls),
      'changed_query_cases':changed,'support_query_rate_change':shifts,'new_model_calls':0,'new_tokenizer_instances':0,'new_task_scores':0,'updates':0}
    dump(B/'FORENSIC_EVIDENCE.json',result);print({'status':result['status'],'duplicate_controls':len(controls),'all_exact':result['all_recorded_duplicate_controls_exact'],'changed_cases':len(changed),'rate_change':shifts},flush=True)
if __name__=='__main__':main()
