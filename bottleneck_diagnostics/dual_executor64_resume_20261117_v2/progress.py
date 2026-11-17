"""Read-only combined progress; never report an interim accuracy or alter selection."""
import json,time
from collections import Counter,defaultdict
from fm_common import B,read
def records(p):
    if not p.exists():return []
    b=p.read_bytes();b=b[:b.rfind(b'\n')+1];return [json.loads(x) for x in b.splitlines() if x]
def main():
    out=B/'real_execution';rows=records(out/'RESTORED_PIPELINES.jsonl')+records(out/'PIPELINES.jsonl');events=records(out/'EVENTS.jsonl');counts=Counter(r['phase'] for r in rows);complete={}
    for phase,n in (('round1',4),('round2',6)):
        tasks=defaultdict(set)
        for r in rows:
            if r['phase']==phase:tasks[r['task_id']].add((r['executor'],r['label']))
        complete[phase]=sum(len(x)==n for x in tasks.values())
    training=[read(p) for p in out.glob('TRAIN_GROUP_*.json')];host=[e for e in events if e['type']=='HOST_SAMPLE'];attempts=sum(e['type']=='GLM_ATTEMPT' for e in events)
    print(json.dumps({'at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'phase':events[-1]['phase'] if events else 'starting','combined_complete_pipelines':dict(counts),'complete_query_tasks':complete,'new_GLM_attempts':attempts,'cumulative_GLM_attempts':215+attempts,'new_network_retries':sum(e['type']=='NETWORK_BACKOFF' for e in events),'training_groups_completed':len(training),'updates_recorded':sum(r['updated'] for r in training),'GPU_loaded_this_resume':(B/'qwen_execution/model_metadata.json').exists(),'last_Windows_headroom_GiB':host[-1]['headroom_GiB'] if host else None,'status':read(out/'RUN_STATUS.json') if (out/'RUN_STATUS.json').exists() else 'RUNNING'}))
if __name__=='__main__':main()
