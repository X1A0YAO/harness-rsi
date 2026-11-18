"""Derive concise stage and candidate counts from immutable execution audits."""
from collections import Counter
from statistics import mean

from experiment_bootstrap import HERE
from common import read,dump,digest


def stage_report(stage):
    audit=read(HERE/(stage.upper()+'_AUDIT.json'))
    data=read(HERE/stage/'RESULTS.json')
    review_path=HERE/(stage.upper()+'_REVIEW.json')
    review=read(review_path)['slots'] if review_path.exists() else {}
    result={}
    split='screen' if stage=='screen' else 'score'
    for arm,blocks in audit['arms'].items():
        families={}
        for f,b in blocks.items():
            slots=[]
            seen={}
            for key in b['slots']:
                mark=audit['slots'][key]
                p=HERE/stage/(key+'_generation.json')
                if p.is_file():
                    raw=read(p)['text']
                else:
                    source=next(r for r in data['families'][f]['candidates'] if r['key']==key)
                    raw=source['supervised_text']
                exact=digest(raw) if raw else None
                seen[exact]=seen.get(exact,0)+bool(raw)
                slot={'key':key,'raw_exact_duplicate':bool(raw) and seen[exact]>1,
                      'earliest_failure':mark['earliest_failure'],'status':mark['response_and_protocol']['status'],
                      'mechanism':review.get(key,{}).get('mechanism','not_applied' if not mark['patch']['applied'] else 'unreviewed'),
                      'answers':mark['answers'],'truncated':mark['response_and_protocol']['truncated']}
                if slot['mechanism'] in ('format_only','trace_only','inactive_code','unchanged_solve') and mark['patch']['applied']:
                    slot['earliest_failed_solving_milestone']='execute_new_solve'
                else:
                    slot['earliest_failed_solving_milestone']=slot['earliest_failure']
                slots.append(slot)
            m=b['metrics'][split] if stage=='screen' else b['metrics']
            answers=[r['answers'][split] for r in slots if split in r['answers']]
            families[f]={'sampled':b['sampled'],'applied':b['applied'],'seed_full_credit':m['seed_perfect'],
                        'seed_mean':m['seed'],'independent_questions':2,
                        'active_solving_edits':sum(r['mechanism']=='active_solve' for r in slots),
                        'unreviewed_applied':sum(r['mechanism']=='unreviewed' for r in slots),
                        'full_credit_candidate_question_pairs':sum(r['success'] for r in answers),
                        'actual_candidate_question_pairs':sum(r['n'] for r in answers),
                        'rescued':sum(r['rescue'] for r in answers),'regressed':sum(r['regression'] for r in answers),
                        'official_mean':m['mean_official'],'zero_failure_mean':m['mean_zero_failure'],'slots':slots}
        result[arm]=families
    return {'arms':result,'telemetry':data['telemetry'],'exit':read(HERE/(stage.upper()+'_EXIT.json'))}


def main():
    result={'stages':{}}
    for stage in ('few','screen','train'):
        if (HERE/(stage.upper()+'_AUDIT.json')).exists():
            result['stages'][stage]=stage_report(stage)
    if (HERE/'SELECTION.json').exists():
        r=read(HERE/'SELECTION.json')
        result['selection']={'accepted':len(r['selected']),'slots':r['screen'],'reward_groups':r['reward_groups']}
    if (HERE/'train/TRAINING_SEALED.json').exists():
        result['training']=read(HERE/'train/TRAINING_SEALED.json')
    if (HERE/'GLM_RESPONSES.json').exists():
        rows=read(HERE/'GLM_RESPONSES.json')['slots']
        result['teacher_costs']={'requests':len(rows),'statuses':dict(Counter(r['status'] for r in rows)),
            'input':sum((r.get('usage') or {}).get('input_tokens',0) or 0 for r in rows),
            'output':sum((r.get('usage') or {}).get('output_tokens',0) or 0 for r in rows),
            'slots_with_usage':sum(bool(r.get('usage')) for r in rows)}
    dump(HERE/'SUMMARY.json',result)
    for stage,item in result['stages'].items():
        for arm,fs in item['arms'].items():
            print(stage,arm,[(f,{k:v for k,v in m.items() if k!='slots'}) for f,m in fs.items()],
                  'macro',mean(m['official_mean'] for m in fs.values()),flush=True)


if __name__=='__main__':
    main()
