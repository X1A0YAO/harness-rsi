from fm_common import B,read,save
from fm_engine import NAMES
def main():
    qs=[read(p) for p in (B/'real_execution').glob('pipeline_*.json') if read(p)['purpose']=='eval_query']
    sets=[{p['task_id'] for p in qs if p['label']==name} for name in NAMES]
    common=set.intersection(*sets)
    rows={name:{'n':len(common),'correct':sum(p['score']['correct'] for p in qs if p['label']==name and p['task_id'] in common),'strict':sum(p['score']['strict'] for p in qs if p['label']==name and p['task_id'] in common)} for name in NAMES}
    save(B/'ALL_FIVE_COMMON_RESULTS.json',{'tasks':sorted(common),'evaluation':rows,'not_full64':True,'time_censoring_may_be_informative':True})
    with (B/'REPORT.md').open('a',encoding='utf8') as f:
        f.write('\n## 五组完全相同题目的对照\n\n|策略|正确/共同题数|严格合法/共同题数|\n|---|---:|---:|\n')
        for name,r in rows.items():f.write(f'|{name}|{r["correct"]}/{r["n"]}|{r["strict"]}/{r["n"]}|\n')
        f.write('\n只用于共同完成的固定前缀，不能代替64题评价。后续公平对照提案见NEXT_STAGE_PROPOSAL.md，目前仅方案、未授权执行。\n')
    print(rows)
if __name__=='__main__':main()
