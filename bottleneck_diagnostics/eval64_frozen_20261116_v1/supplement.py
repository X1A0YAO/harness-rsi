"""Additional descriptive costs and policy tables, from completed logs only."""
import json,collections
from fm_common import B,read,save
def main():
    a=read(B/'ANALYSIS.json');o=B/'real_execution';s=B/'real_supervision'
    req=[read(p) for p in o.glob('request_*.json')];resp=[read(p) for p in o.glob('response_*.json')];teachers=[read(p) for p in o.glob('teacher_*.json')]
    telemetry=[json.loads(x) for x in (s/'telemetry.jsonl').read_text().splitlines()]
    costs={'Executor_input_tokens':sum(len(r['input_ids']) for r in req),'Executor_generated_tokens':sum(len(r['generated_ids']) for r in resp),'Proposer_scoring_input_tokens':sum(len(r['input_ids']) for r in teachers),'Proposer_scored_completion_tokens_not_generated':sum(len(r['completion_ids']) for r in teachers),'min_running_commit_headroom_gib':min((r['headroom_gib'] for r in telemetry),default=None),'max_observed_GPU_allocated':max((r.get('resource',{}).get('GPU_allocated',0) for r in resp+teachers),default=None),'max_GPU_peak_after_loader_reset':max((r.get('resource',{}).get('GPU_peak_allocated',0) for r in resp+teachers),default=None),'memory_admission':read(s/'admission.json'),'final_memory':read(s/'final_memory.json') if (s/'final_memory.json').exists() else None}
    save(B/'COSTS.json',costs)
    with (B/'REPORT.md').open('a',encoding='utf8') as f:
        f.write('\n## 配置与概率变化\n\n|策略|episode配置频率|\n|---|---|\n')
        for name,freq in a['configuration_frequency_by_episode'].items():f.write(f'|{name}|{freq}|\n')
        f.write('\n初始到终点贪心配置相同比例：'+str(a['initial_terminal_same_configuration_fraction'])+'。\n\n')
        f.write('|episode/条件|同一配置|draft熵变化|review熵变化|最大概率变化|\n|---|---|---:|---:|---:|\n')
        for r in a['policy_changes']:f.write(f'|{r["episode"]}/{r["condition"]}|{r["same_greedy_action"]}|{r["entropy_delta"][0]:.6g}|{r["entropy_delta"][1]:.6g}|{r["max_probability_change"]:.6g}|\n')
        f.write('\n输入/输出与资源明细见COSTS.json：`'+str(costs)+'`。GPU峰值是loader reset后的观测值，不代表加载瞬态峰值。\n')
    print('Saved supplemental costs and policy summary')
if __name__=='__main__':main()
