"""Read-only reporting: complete pairs, episode-cluster uncertainty and real cost."""
import argparse,csv,hashlib,json,math,random
from collections import Counter,defaultdict
from pathlib import Path
from fm_common import B,ROOT,ASSETS,read,save,sha
def records(p):
    if not p.exists():return []
    raw=p.read_bytes();raw=raw[:raw.rfind(b'\n')+1]
    return [json.loads(x) for x in raw.splitlines() if x]
def wilson(k,n):
    if not n:return None
    z=1.959963984540054;p=k/n;d=1+z*z/n;a=(p+z*z/(2*n))/d;b=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0,a-b),min(1,a+b)]
def comparison(rs,left,right):
    by=defaultdict(dict)
    for r in rs:
        if r['label'] in (left,right):by[r['task_id']][r['label']]=r
    pairs=[]
    for key,d in by.items():
        if set(d)=={left,right}:
            a=d[left];b=d[right];v=int(a['correct'])-int(b['correct']);pairs.append({'task_id':key,'episode':a['episode'],'left_correct':int(a['correct']),'right_correct':int(b['correct']),'difference':v,'rescue':int(v==1),'regression':int(v==-1)})
    n=len(pairs);rescue=sum(x['rescue'] for x in pairs);reg=sum(x['regression'] for x in pairs);nd=rescue+reg
    exact_p=min(1.,2*sum(math.comb(nd,i) for i in range(min(rescue,reg)+1))/2**nd) if n else None
    ci=None
    if n==64:
        clusters=[[p['difference'] for p in pairs if p['episode']==ep] for ep in range(8)]
        assert all(len(x)==8 for x in clusters)
        rng=random.Random(64042);means=sorted(sum(sum(clusters[rng.randrange(8)]) for _ in range(8))/64 for _ in range(10000));ci=[means[249],means[9749]]
    return {'left':left,'right':right,'complete_pairs':n,'rescue':rescue,'regression':reg,'mean_paired_difference':(rescue-reg)/n if n else None,'episode_cluster_bootstrap95':ci,'bootstrap_replicates':10000 if ci else 0,'nominal_exact_McNemar_p':exact_p,'pairs':pairs,'caveat':'8 support-conditioned episodes; nominal p is descriptive; do not treat repeated service requests as independent tasks'}
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('round1','final'),required=True);args=parser.parse_args()
    out=B/'real_execution';dest=B/('round1_summary' if args.stage=='round1' else 'final_summary');dest.mkdir(exist_ok=False)
    old=B.parent/'dual_executor64_20261117_v1/real_execution';raw=records(out/'RESTORED_PIPELINES.jsonl')+records(out/'PIPELINES.jsonl');events=records(old/'EVENTS.jsonl')+records(out/'EVENTS.jsonl');calls=records(old/'GLM_RESULTS.jsonl')+records(out/'GLM_RESULTS.jsonl')
    phases=('round1',) if args.stage=='round1' else ('round1','round2');stats={};contrasts={}
    for phase in phases:
        for ex in ('qwen','glm'):
            rs=[r for r in raw if r['phase']==phase and r['executor']==ex];labels=('BASE','P0') if phase=='round1' else ('BASE','P0','P1')
            stats[phase,ex]={label:{'planned':64,'completed':sum(r['label']==label for r in rs),'strict':sum(r['strict'] for r in rs if r['label']==label),'correct':sum(r['correct'] for r in rs if r['label']==label)} for label in labels}
            for v in stats[phase,ex].values():v['missing']=64-v['completed'];v['Wilson95_nominal']=wilson(v['correct'],v['completed'])
            contrasts[phase,ex]={'P0_minus_BASE':comparison(rs,'P0','BASE')}
            if phase=='round2':contrasts[phase,ex].update(P1_minus_P0=comparison(rs,'P1','P0'),P1_minus_BASE=comparison(rs,'P1','BASE'))
    training=[read(p) for p in sorted(out.glob('TRAIN_GROUP_*.json'))] if args.stage=='final' else []
    policies=[read(p) for p in sorted(out.glob('POLICY_*.json')) if args.stage=='final' or p.name.startswith('POLICY_P0_')]
    usage=[((r['value'].get('result') or {}).get('response') or {}).get('metadata',{}).get('usage') for r in calls];usage=[x for x in usage if isinstance(x,dict)]
    totals={k:sum(u.get(k,0) or 0 for u in usage) for k in ('input_tokens','output_tokens','total_tokens')}
    a={'stage':args.stage,'run_status':read(out/'RUN_STATUS.json') if (out/'RUN_STATUS.json').exists() else {'status':'RUNNING_STAGE_SNAPSHOT'},'stats':{str(k):v for k,v in stats.items()},'contrasts':{str(k):v for k,v in contrasts.items()},'query_count':64,'episode_count':8,'policy_selections':[{k:p[k] for k in ('label','episode','executor','argmax','probabilities','entropy','parameter_sha256')} for p in policies],'training_groups':len(training),'successful_updates':sum(r['updated'] for r in training),'all_equal_reward_groups':sum(r['all_rewards_equal'] for r in training),'zero_advantage_group_fraction':sum(r['all_rewards_equal'] for r in training)/len(training) if training else None,'nonzero_advantage_candidate_fraction':sum(a!=0 for r in training for a in r['advantages'])/(4*len(training)) if training else None,'gradient_coefficient_zero_groups':sum(not r['updated'] for r in training),'GLM_attempts_recorded':sum(e['type']=='GLM_ATTEMPT' for e in events),'GLM_result_count':len(calls),'GLM_results_with_usage':len(usage),'GLM_usage':totals,'GLM_reasoning_tokens':sum((u.get('output_tokens_details') or {}).get('reasoning_tokens',0) or 0 for u in usage),'monetary_cost':None,'initial_checkpoint':read(B/'INITIAL_CHECKPOINT.json'),'missing_exact_policy_return':'Only selected configurations evaluated; no counterfactual5-action reward grid on heldout tasks','source_sha256':sha(B/'summarize.py')}
    if args.stage=='round1':
        support=[r for r in raw if r['phase']=='support'];query=[r for r in raw if r['phase']=='round1']
        assert len(query)==256 and len(support)==32,'round1 must finish before stage snapshot'
        with (dest/'IMMUTABLE_STAGE_PIPELINES.jsonl').open('x') as f:
            for r in support+query:f.write(json.dumps(r,separators=(',',':'))+'\n')
    save(dest/'ANALYSIS.json',a)
    lines=['# 64题双Executor：'+('第一轮阶段报告' if args.stage=='round1' else '两轮最终报告'),'',
    'P0为旧v6六次更新后的Qwen3-1.7B LoRA，非原始base。本轮支持/训练/64题query完全去重，官方test未用。两个Executor各自独立support反馈，Proposer用真实序列评分选择5种局部菜单动作，未硬编码旧QUANTITIES。统计严格格式与gold正确性，API完成不等于任务成功。','',
    '|阶段|Executor|条件|完成/64|格式合法|正确|','|---|---|---|---:|---:|---:|']
    for (phase,ex),groups in stats.items():
        for label,v in groups.items():lines.append(f'|{phase}|{ex}|{label}|{v["completed"]}/64|{v["strict"]}|{v["correct"]}|')
    lines+=['','缺失不填0；未完成前缀可能受时限/任务长度影响，不能当无偏64题结果。','',
    '|阶段|Executor|配对差|完整配对|rescue|regression|平均差|episode bootstrap95%|','|---|---|---|---:|---:|---:|---:|---|']
    for (phase,ex),cs in contrasts.items():
        for name,c in cs.items():
            delta='缺失' if c['mean_paired_difference'] is None else f'{c["mean_paired_difference"]:+.1%}';ci='缺失/不足64配对' if c['episode_cluster_bootstrap95'] is None else str(c['episode_cluster_bootstrap95'])
            lines.append(f'|{phase}|{ex}|{name}|{c["complete_pairs"]}|{c["rescue"]}|{c["regression"]}|{delta}|{ci}|')
    lines+=['','区间以8个support-conditioned episode为簇、固定seed64042抽样10000次，只在64题配对完整时计算；不能把服务重试或多阶段请求当新题。ANALYSIS.json保留逐题结果、描述性Wilson区间与名义McNemar值，政策共享反馈与小样本须限制显著性解读。','',
    '## Proposer实际选择','', '|策略|Executor|8个episode动作索引计数|','|---|---|---|']
    for label in ('P0','P1'):
        for ex in ('qwen','glm'):
            ps=[p for p in policies if p['label']==label and p['executor']==ex]
            if ps:lines.append(f'|{label}|{ex}|{dict(sorted(Counter(p["argmax"] for p in ps).items()))}|')
    lines+=['','动作0=No-op，1=仅draft QUANTITIES，2=仅draft EQUATION，3=仅review RECOMPUTE，4=仅review UNITS。完整分布、熵、输入摘要和checkpoint参数hash保留，不将argmax不变等同完整概率分布不变。','',
    '## 学习与费用','',f'本摘要记录训练组{len(training)}、成功任务更新{a["successful_updates"]}，非零advantage候选比例={a["nonzero_advantage_candidate_fraction"]}，全同奖组比例={a["zero_advantage_group_fraction"]}。人工数值gate不计任务学习，零系数组不推进Adam；完整组日志保存reward/adv/logprob/梯度/更新及Adam矩范数。第一轮摘要的训练数据为空只表示阶段截取，不预判后续学习。','',
    f'截至摘要：GLM尝试回执{len(calls)}，有usage的回执{len(usage)}，观测token={totals}，推理token={a["GLM_reasoning_tokens"]}。失败或inflight缺usage不能当免费；cost未知不报货币价格。完整最终资源/清理状态见RUN_STATUS，Qwen计数和数值gate见qwen_execution。', '',
    'Qwen为固定NF4基座、所有Executor调用禁用Proposer LoRA，greedy、512/64输出cap；GLM为已验收final-message合同，研究reviewer system/文本角色/4096 cap且seed不可控。跨Executor原始分数不是同成本模型比较，应分别看同Executor中的BASE/P0/P1配对。','',
    '## 可支持的结论与限制','',
    '有效Harness候选与权重更新新增收益分开：第一轮P0−BASE只检验既有checkpoint的修改；只有第二轮同期P1−P0才直接检验本轮权重更新贡献，P1−BASE不能替代。P1固定为16组结束后唯一终点，未按64题挑checkpoint；64题答案/逐题结果未进入训练或动作选择。','',
    '未穷举评价集5动作，因此精确策略期望收益缺失，不能将贪心正确率冒充精确期望。本轮单seed、小菜单、8个支持情境，不是自由代码修改、跨父Harness泛化、Two-step或局部最优证明。也没有GRPO同预算新训练分支。模型可能在预训练中见过GSM8K，当前去重仅保证未用于本项目历史任务/日志，不承诺预训练无污染。','',
    '若参数更新无有效信用或新增收益不稳定，应MODIFY/STOP，如实报告；不能因用户授权更新而制造假梯度或借额外采样宣称算法优越。第一轮报告是阶段材料，不是最终训练结论。完整query/支持/训练记录、接口边界、预算和失败见PLAN及原始日志。','']
    with (dest/'EXPERIMENT_RLOO_REPORT.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    with (dest/'TRAINING_CURVE.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['group','executor','episode','reward_mean','nonzero_advantages','entropy','actual_update','raw_gradient_norm','update_norm'])
        for r in training:w.writerow([r['group'],r['executor'],r['episode'],sum(r['rewards'])/4,sum(x!=0 for x in r['advantages']),r['entropy'],r['updated'],r.get('update',{}).get('raw_gradient_norm'),r.get('update',{}).get('update_norm')])
    print(json.dumps({'stage':args.stage,'stats':a['stats'],'updates':a['successful_updates'],'report':str(dest/'EXPERIMENT_RLOO_REPORT.md')}))
if __name__=='__main__':main()
