"""Read only completed JSONL records; do not inspect interim correctness."""
from collections import Counter,defaultdict
import json,time
from fm_common import B,read
from summarize import records
def main():
    out=B/'real_execution';rs=records(out/'PIPELINES.jsonl');events=records(out/'EVENTS.jsonl');counts=Counter(r['phase'] for r in rs);tasks={}
    for phase,required in (('round1',4),('round2',6)):
        d=defaultdict(set)
        for r in rs:
            if r['phase']==phase:d[r['task_id']].add((r['executor'],r['label']))
        tasks[phase]=sum(len(v)==required for v in d.values())
    training=[read(p) for p in out.glob('TRAIN_GROUP_*.json')];host=[r for r in events if r['type']=='HOST_SAMPLE']
    v={'at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'phase':events[-1]['phase'] if events else 'loading','completed_pipelines':dict(counts),'complete_query_tasks':tasks,'training_groups_completed':len(training),'updates_recorded':sum(r['updated'] for r in training),'GLM_attempts_started':sum(r['type']=='GLM_ATTEMPT' for r in events),'network_retries':sum(r['type']=='NETWORK_BACKOFF' for r in events),'last_Windows_headroom_GiB':host[-1]['headroom_GiB'] if host else None,'run_status':read(out/'RUN_STATUS.json') if (out/'RUN_STATUS.json').exists() else 'RUNNING'}
    print(json.dumps(v))
if __name__=='__main__':main()
