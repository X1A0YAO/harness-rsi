"""Read-only report wiring for the two provenance-tagged acquisition batches."""
from fm_common import B,ROOT,save,sha
OLD=B.parent/'dual_executor64_20261117_v1'
def main():
    for old,new in (('summarize.py','summarize.py'),('policy_attribution.py','policy_attribution.py'),('cost_audit.py','cost_audit.py')):
        text=(OLD/old).read_text()
        if old=='summarize.py':
            text=text.replace("raw=records(out/'PIPELINES.jsonl');events=records(out/'EVENTS.jsonl');calls=records(out/'GLM_RESULTS.jsonl')","old=B.parent/'dual_executor64_20261117_v1/real_execution';raw=records(out/'RESTORED_PIPELINES.jsonl')+records(out/'PIPELINES.jsonl');events=records(old/'EVENTS.jsonl')+records(out/'EVENTS.jsonl');calls=records(old/'GLM_RESULTS.jsonl')+records(out/'GLM_RESULTS.jsonl')")
        elif old=='policy_attribution.py':
            text=text.replace("raw=records(out/'PIPELINES.jsonl');stats={}","raw=records(out/'RESTORED_PIPELINES.jsonl')+records(out/'PIPELINES.jsonl');stats={}")
        else:
            text=text.replace("events=records(out/'EVENTS.jsonl');pipelines=records(out/'PIPELINES.jsonl');calls=records(out/'GLM_RESULTS.jsonl')","old=B.parent/'dual_executor64_20261117_v1/real_execution';events=records(old/'EVENTS.jsonl')+records(out/'EVENTS.jsonl');pipelines=records(out/'RESTORED_PIPELINES.jsonl')+records(out/'PIPELINES.jsonl');calls=records(old/'GLM_RESULTS.jsonl')+records(out/'GLM_RESULTS.jsonl')")
            text=text.replace("q=read(B/'qwen_execution'/f'request_{v[\"receipt\"]:03d}.json')","q=read(B.parent/r['origin_run']/'qwen_execution'/f'request_{v[\"receipt\"]:03d}.json')")
        with (B/new).open('x') as f:f.write(text)
    save(B/'REPORT_DERIVATION.json',{'source':OLD.name,'source_sha256':{n:sha(OLD/n) for n in ('summarize.py','policy_attribution.py','cost_audit.py')},'changes':['aggregate prior immutable rows plus new rows','cost stages resolve request receipt within each origin_run','old failed attempts included in cumulative totals'],'new_model_or_API_calls':0})
    print('Prepared report aggregation only; no model/API')
if __name__=='__main__':main()
