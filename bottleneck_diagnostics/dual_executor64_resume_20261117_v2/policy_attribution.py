"""Read-only mechanism checks: same action, reward noise and synchronous controls."""
from collections import defaultdict
import json
from fm_common import B,read,save,sha
from summarize import records,comparison
def pair_summary(rows,a,b):
    pairs=defaultdict(dict)
    for r in rows:
        if r['label'] in (a,b):pairs[r['task_id']][r['label']]=r
    same=[];different=[]
    for task,d in pairs.items():
        if set(d)!={a,b}:continue
        x,y=d[a],d[b];record={'task_id':task,'episode':x['episode'],'a_correct':int(x['correct']),'b_correct':int(y['correct']),'rescue':int(x['correct'] and not y['correct']),'regression':int(not x['correct'] and y['correct']),'same_draft':x['draft']['text']==y['draft']['text'],'same_review':x['review']['text']==y['review']['text']}
        (same if x['operations']==y['operations'] else different).append(record)
    return {name:{'N':len(rs),'rescue':sum(r['rescue'] for r in rs),'regression':sum(r['regression'] for r in rs),'draft_text_changes':sum(not r['same_draft'] for r in rs),'review_text_changes':sum(not r['same_review'] for r in rs),'records':rs} for name,rs in (('same_operation',same),('different_operation',different))}
def main():
    out=B/'real_execution';dest=B/'final_summary';assert (out/'RUN_STATUS.json').exists()
    raw=records(out/'RESTORED_PIPELINES.jsonl')+records(out/'PIPELINES.jsonl');stats={}
    for ex in ('qwen','glm'):
        rows=[r for r in raw if r['phase']=='round2' and r['executor']==ex];stats[ex]=pair_summary(rows,'P1','P0')
    controls={}
    for ex in ('qwen','glm'):
        for label in ('BASE','P0'):
            rows=[dict(r,label=r['phase']) for r in raw if r['label']==label and r['executor']==ex and r['phase'] in ('round1','round2')]
            controls[ex,label]=pair_summary(rows,'round2','round1')
    groups=[read(p) for p in sorted(out.glob('TRAIN_GROUP_*.json'))];noise=[]
    for g in groups:
        rewards=defaultdict(set)
        for a,r in zip(g['indices'],g['rewards']):rewards[a].add(r)
        if any(len(v)>1 for v in rewards.values()):noise.append({'group':g['group'],'executor':g['executor'],'task_id':g['task_id'],'indices':g['indices'],'rewards':g['rewards'],'updated':g['updated']})
    a={'P1_vs_P0_attribution':stats,'fixed_control_cross_round_variation':{str(k):v for k,v in controls.items()},'same_action_different_reward_training_groups':noise,'total_observed_training_groups':len(groups),'source_sha256':sha(B/'policy_attribution.py'),'interpretation':'Same Harness operation and fixed Executor: fresh service output differences alone cannot establish benefit caused by changed Proposer weights; sampling-policy expected reward remains unknown without counterfactual rewards.'}
    save(dest/'ATTRIBUTION.json',a)
    lines=['# 权重更新收益的可归因性补充','',
    '本补充仅分析已有记录，0新模型/API请求。P1对P0的同期分数差还须检查是否实际选择不同Harness：若配置相同，Executor并不读取Proposer adapter，GLM的新输出差不能归因为权重学习。概率分布变化本身也不保证贪心任务收益变化。','',
    '|Executor|相同操作配对数|其中rescue/regression|不同操作配对数|其中rescue/regression|','|---|---:|---|---:|---|']
    for ex,v in stats.items():
        s=v['same_operation'];d=v['different_operation'];lines.append(f'|{ex}|{s["N"]}|{s["rescue"]}/{s["regression"]}|{d["N"]}|{d["rescue"]}/{d["regression"]}|')
        if s['N']==64:lines.append(f'\n{ex}：64题上P1与P0均执行同一种Harness修改。任何同期成绩差不能作为本轮权重更新改变贪心修改策略的证据；策略采样分布的期望收益仍缺5动作反事实。')
    lines+=['','|固定控制|Executor|跨轮相同操作配对|rescue/regression|draft文本变化|review文本变化|','|---|---|---:|---|---:|---:|']
    for (ex,label),v in controls.items():
        s=v['same_operation'];lines.append(f'|{label}|{ex}|{s["N"]}|{s["rescue"]}/{s["regression"]}|{s["draft_text_changes"]}|{s["review_text_changes"]}|')
    lines+=['','固定控制跨轮翻转可提示服务/执行差异；仅两轮、非共享随机数，不冒充完整Executor方差估计。若Qwen同配置也出现输出差，须标为可复现性问题，不能静默当训练提升。','',
    f'训练中发现同一组、同一动作出现不同二值奖励的组数：{len(noise)}/{len(groups)}。这些组及完整样本在ATTRIBUTION.json保留。全相同动作的score-gradient相消必须跳过更新，即使该组reward受服务噪声而不同；不得用假的区分度推进Adam。','',
    '本分析不改变reward、候选选择、步数或checkpoint。有效候选的P0−BASE、本轮更新贡献的同期P1−P0、以及不变Harness的运行波动应分开报告；缺失配对不补采或填零。','']
    with (dest/'ATTRIBUTION_REPORT.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    with (dest/'EXPERIMENT_RLOO_REPORT.md').open('a',encoding='utf8') as f:f.write('\n\n## 权重贡献的进一步检查\n\n详见[可归因性补充](ATTRIBUTION_REPORT.md)及逐题ATTRIBUTION.json；相同操作下的服务输出差不能直接归因于Proposer权重更新。\n')
    print(json.dumps({ex:{k:v['N'] for k,v in stats[ex].items()} for ex in stats}))
if __name__=='__main__':main()
