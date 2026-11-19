"""Trace every applied candidate and compute question-level rescue coverage."""
from rerun import BOOT,HERE
from audit_execution import check_slot
from audit_paths import worker_source
from common import dump,read,sha


def main():
    exit=read(HERE/'EXIT.json')
    if exit['exit_code'] or not exit['model_process_exited']:
        raise RuntimeError('GPU run was not completed')
    out=HERE/'execution'
    report=read(out/'RESULTS.json')
    seed=report['seed']['rows']
    data=read(BOOT/'FEW_DATA.json')
    replay=HERE/'cpu_replay'
    replay.mkdir()
    worker=replay/'worker.py'
    worker.write_text(worker_source(),encoding='utf-8')
    union=set()
    rows=[]
    for slot in report['slots']:
        audited=check_slot(slot,'few',data,{'maze':report['seed']},out,BOOT/'few',replay,worker,('score',))
        actual=slot.get('score',{}).get('rows',[])
        bases=list(zip(seed,actual,strict=True)) if actual else []
        rescued=[old['task_key'] for old,new in bases if old['score']<1==new['score']]
        regressed=[old['task_key'] for old,new in bases if old['score']==1>new['score']]
        union.update(rescued)
        rows.append({k:slot[k] for k in ('key','branch','proposer_seed','new_tokens','stop','last_token',
           'prefix_1024_equal','first_divergence_1_based','bfs_text','manifest_marker_present','status','parse_errors')})
        rows[-1].update(audit=audited,actual_scores=[a['score'] for a in actual],
            score_statuses=[a['status'] for a in actual],correct=sum(a['score']==1 for a in actual) if actual else None,
            rescued=rescued,regressed=regressed,entered_execution=bool(actual))
    counts=report['telemetry']['counts']
    if counts['proposer_requests']!=2 or counts['updates'] or counts['backwards'] or counts['external_api_calls']:
        raise RuntimeError('Generation/update accounting changed')
    dump(HERE/'SUMMARY.json',{'slots':rows,'seed_scores':{r['task_key']:r['score'] for r in seed},
        'seed_full_credit':sum(r['score']==1 for r in seed),'rescued_question_ids':sorted(union),
        'unique_rescued':len(union),'entered_execution':sum(r['entered_execution'] for r in rows),
        'raw_results_sha256':sha(out/'RESULTS.json'),'telemetry':report['telemetry'],'wall_seconds':exit['elapsed_seconds']})


if __name__=='__main__':
    main()
