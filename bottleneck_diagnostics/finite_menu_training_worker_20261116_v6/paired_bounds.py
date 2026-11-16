"""Sharp paired expectation-change bounds from existing binary reward observations.

Unknown cells are variables shared by initial and terminal policies, not imputed labels.
Enumerate all binary completions only to verify bounds; no model execution or new data.
"""
import itertools
from fm_common import B, read, save

def main():
    a=read(B/'ANALYSIS.json')
    assert a['status']=='COMPLETE'
    o=B/'real_execution'; grid={}
    drafts=['DRAFT_BASE','DRAFT_QUANTITIES','DRAFT_EQUATION']
    reviews=['REVIEW_BASE','REVIEW_RECOMPUTE','REVIEW_UNITS']
    for p in o.glob('pipeline_*.json'):
        r=read(p)
        if r['purpose']!='eval_query':continue
        action=(drafts.index(r['operations']['draft_instruction']),reviews.index(r['operations']['review_instruction']))
        cell=grid.setdefault(r['task_id'],{})
        value=int(r['score']['correct'])
        assert action not in cell or cell[action]==value
        cell[action]=value
    seals=read(o/'EVALUATION_POLICY_SEAL.json'); records=[]; enumeration_count=0
    for condition in ('full','masked'):
        tasks=[]
        for episode in read(B/'assets/EVALUATION_EPISODES.json'):
            def probs(which):
                return next(r['behavior']['probabilities'] for r in seals if r['episode']==episode['episode'] and r['policy']==which+'_'+condition)
            pi,pf=probs('initial'),probs('terminal')
            delta={(d,r):pf[0][d]*pf[1][r]-pi[0][d]*pi[1][r] for d,r in itertools.product(range(3),repeat=2)}
            for key in episode['query_ids']:
                known=sum(delta[x]*v for x,v in grid[key].items())
                unknown=[v for x,v in delta.items() if x not in grid[key]]
                lower=known+sum(min(0,v) for v in unknown)
                upper=known+sum(max(0,v) for v in unknown)
                completions=[known+sum(x*y for x,y in zip(unknown,bits)) for bits in itertools.product((0,1),repeat=len(unknown))]
                assert abs(min(completions)-lower)<1e-12 and abs(max(completions)-upper)<1e-12
                enumeration_count+=len(completions)
                tasks.append({'task_id':key,'known_cells':len(grid[key]),'unknown_cells':len(unknown),'lower':lower,'upper':upper})
        records.append({'condition':condition,'tasks':tasks,'average_lower':sum(r['lower'] for r in tasks)/8,
                        'average_upper':sum(r['upper'] for r in tasks)/8})
    save(B/'PAIRED_EXPECTATION_BOUNDS.json',{'status':'PASS_CPU_BINARY_COMPLETION_BOUND_CHECK',
         'definition':'terminal minus initial exact policy expectation, conditional on these eight fixed query tasks',
         'assumptions':'Same frozen deterministic Executor and unchanged binary reward table shared by policies',
         'unknown_rewards_not_observed_or_imputed':True,'records':records,'CPU_bound_completions_checked':enumeration_count,
         'new_model_calls':0})
    full,masked=records
    wrong=[r for r in a['joint_confidence'] if r['chosen_joint_correct']==0]
    initial=next(r for r in wrong if r['policy']=='initial_full')
    terminal=next(r for r in wrong if r['policy']=='terminal_full')
    assert initial['task_id']==terminal['task_id']
    text=f'''# v6 结果解读：真实更新与收益证据分开

本轮已经完成真实权重实验：6次任务更新，总LoRA变化L2约0.0319599。覆盖和有选择的开发课程使6/8组得到非零任务信用，旧v5全部同动作/零信用的工程阻塞已经解除。CPU估计器无偏验证和真实数值gate通过；这不等同于低方差或学习效率优越。

独立贪心成绩H0为6/8，initial_full和terminal_full均7/8。相对H0多出的gsm8k/train/06397在初始策略就已救回，不能记为训练收益。训练前后无新增救回、无新增回归。两个episode四个完整/屏蔽条件的贪心动作均未改变。

新鲜训练执行再次观察到03497和03610在不同配置间有正确率差异；每题新观测8/9配置，缺的格未用历史奖励填充。累计所有组见到9个配置，不意味着每道题都完整穷举九格。01330/01438的新观测分别全对/全错，但本轮各缺一格，不能仅据新数据断言九格全平。

每道独立query只执行了2/9不同配置（其余是五策略中的重复动作）。精确J本身不可识别。将同一未知奖励表同时用于初始和终点，可得到比独立上下界相减更紧的配对界限：

|条件|平均ΔJ下界|平均ΔJ上界|
|---|---:|---:|
|full|{full['average_lower']:.10f}|{full['average_upper']:.10f}|
|masked|{masked['average_lower']:.10f}|{masked['average_upper']:.10f}|

界限公式为已观测格ΣΔp·R，加上未知格Σmin(0,Δp)或Σmax(0,Δp)。已在CPU枚举{enumeration_count}个二值补全实例验证边界；这些是假设空间，不是捏造或采集的标签。两区间均跨0，不能证实期望收益提高，也不能断言期望收益完全没变。它们只针对这8题，不是总体置信区间。

错误题{initial['task_id']}上，执行失败的联合配置选择概率从{initial['chosen_joint_probability']:.9f}变为{terminal['chosen_joint_probability']:.9f}，小幅上升。这里是Proposer选择配置的概率，不是Executor对答案的置信度；不能定位哪个组件错误。这一配置同时用于同episode其他题，平均目标允许正确题收益和个别题损失并存。本轮无足够反事实格，不能把这一变化归因于Adam历史、共享梯度冲突或容量不足。

四个可比条件的review熵均下降，draft熵有升有降；full/masked的概率不同而贪心成绩相同。结果未显示通过训练更好利用反馈。零信用占比降至8/32，但没有多seed/等预算方法对照或重复梯度样本，不能宣称S-CLOO、RLOO或本覆盖方案提高了学习效率。

**MODIFY；本轮停止。** 准入从“无法得到任务更新”推进到“可以安全进行有信号的小规模训练”。当前独立收益证据仍不足以直接批准长时间训练。当前轮已经满足小规模实际改权重请求，不再另外启动重复权重实验。
'''
    with (B/'INTERPRETATION.md').open('x',encoding='utf8') as f:f.write(text)
    with (B/'REPORT.md').open('a',encoding='utf8') as f:
        f.write('\n补充解读与严格配对期望界限见 [INTERPRETATION.md](INTERPRETATION.md)；full平均ΔJ界限为'
                f"[{full['average_lower']:.10f}, {full['average_upper']:.10f}]，跨0。该界限不需要额外模型调用，也不填充缺失奖励。\n")
    print('PASS paired bounds; all intervals contain zero; no new model operations')

if __name__=='__main__':main()
