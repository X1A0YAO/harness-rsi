"""Read-only result analysis after the owned model process has exited."""
import json,math,pathlib,statistics
from common import B,read,dump,sha

def optional(p,default=None):return read(p) if p.exists() else default

def main():
    sup=read(B/'SUPERVISION_RESULT.json')
    if not sup['owned_child_exit']:raise RuntimeError('Model process cleanup not confirmed')
    out=B/'real_execution';status=optional(out/'STATUS.json',{'status':'NO_CHILD_STATUS'})
    result=optional(out/'RESULTS.json',{});counts={}
    for line in (out/'COUNTERS.jsonl').read_text().splitlines() if (out/'COUNTERS.jsonl').exists() else []:
        x=json.loads(line);counts[x['counter']]=x['value']
    counts.update(status.get('counts') or {})
    generation=[read(p) for p in sorted(out.glob('*_generation.json'))]
    stages={role:[x for x in generation if x['role']==role] for role in ('proposer','solver')}
    costs={'counts':counts,'supervision':sup,'completed_generations':{k:len(v) for k,v in stages.items()},
           'rollout_prompt_tokens':sum(len(x['prompt_ids']) for x in generation),
           'rollout_completion_tokens':sum(len(x['completion_ids']) for x in generation),
           'truncated_generations':{k:sum(x['truncated'] for x in v) for k,v in stages.items()},
           'task_Proposer_Solver_external_API_calls':0,'GLM_development_requests':2,'GLM_tokens':None,'GLM_money':None,
           'token_scope':'Logical completed generation inputs/outputs; not FLOPs, not teacher/checkpoint recomputation tokens. Incomplete request is not inferred.'}
    dump(B/'COSTS.json',costs)
    checkpoints=[]
    for f in sorted(out.glob('*.pt')):checkpoints.append({'local_path':str(f),'bytes':f.stat().st_size,'sha256':sha(f),'uploaded':False})
    dump(B/'CHECKPOINT_MANIFEST.json',checkpoints)
    lines=['# Harness Learning 资源适配：GRPO / RLOO 第一轮小试',
           '',f'最终状态：**{status["status"]}**；外部监督退出码 {sup["returncode"]}。',
           '', '本轮是官方协议/奖励的单卡适配验证，**不是原论文数值复现**。保留了全部历史实验。',
           '', '## 实现、CPU与来源',
           '', '- 官方源码固定13946cdeb24057cb3fcdb95c62c6faec642679c7；未修改upstream。',
           '- Reasoning Gym固定21e6d2a9a581b3e11aafe711abfd37402f8482d5，加官方patch；hash f953b6aa3fcc3a63匹配。',
           '- 60个CPU测试用例最终通过（完整57通过+修复用例单独1通过+缓存接口2通过），另4项EOS控制；最终470文件语法通过。',
           '- 实际Torch/Transformers/PEFT的小随机CPU模型分别验证两种非零梯度/参数更新、旧概率、缓存拒绝和Solver逐字节不变。这些不算真实任务学习。',
           '- 真实生产run()的CPU scripted-generation集成实际走过40个子进程任务、36次模拟Solver、12次模拟Proposer和两种零更新组；不算GPU成绩。',
           '- CPU失败均保留，详见CPU_PREPARATION_FAILURES.md。官方固定数据的逻辑题canary缺失，官方脚本跳过；不将hash等同于完整原始数据复核。',
           '', '官方来源：[论文](https://arxiv.org/html/2609.35738v1)、[源码](https://github.com/AlvinZH04/Harness-Learning/tree/13946cdeb24057cb3fcdb95c62c6faec642679c7)、[奖励定义](https://github.com/AlvinZH04/Harness-Learning/blob/13946cdeb24057cb3fcdb95c62c6faec642679c7/he_rl/reward/README.md)。',
           '', '## 资源及复现偏差',
           '', '| 项目 | 本轮 |', '|---|---|',
           '| 初始化 | Qwen3-1.7B NF4 + fresh r8 FP32 LoRA；没有使用历史菜单adapter |',
           '| 缺失产物 | 官方SFT权重/432轨迹/证据池/固定评价数据/日志未取得；Base→RL不能称SFT→RL复现 |',
           '| 数据 | 生成的替代切片，maze训练、count_primes OOD；每切片2题，10题hash互斥 |',
           '| 输出 | Proposer768、Solver384；双EOS，支持局部代码修改及最多2个Solver请求/题；细则见RUNTIME_SURFACE.md |',
           '| 训练 | seed42，K4，每算法最多1组/1更新，共享初始化/题目/奖励/配对采样seed |',
           '| 预算 | 一次加载，60任务/60Solver/24Proposer，最多2更新、12反向，60分钟，失败不重试 |',
           '', '没有更换为GSM8K、没有新增答案格式0.5分、没有将菜单动作冒充代码修改。独立子进程只收源码和公开问题；评分entry留在父进程。',
           '', '## 实际执行与成本', '', '```json',json.dumps(costs,ensure_ascii=False,indent=2),'```']
    if (out/'admission_preimport.json').exists():lines+=['','初始Windows内存准入：`'+json.dumps(read(out/'admission_preimport.json'),ensure_ascii=False)+'`。']
    if (out/'GPU_ADMISSION.json').exists():lines+=['','GPU准入：`'+json.dumps(read(out/'GPU_ADMISSION.json'),ensure_ascii=False)+'`。']
    if not result:
        failure=optional(out/'FAILURE.json',{})
        lines+=['','## 停止原因','', '```json',json.dumps(failure,ensure_ascii=False,indent=2),'```',
                '', '未取得完整结果。禁止把未执行/中断的训练、零优势比例或评价填成0分。已完成逐题与候选记录仍保留在real_execution。']
    else:
        lines+=['','## 独立正确性与代码有效性','', '| 条件 | 任务族 | 成功/实际题执行 | task score |', '|---|---|---:|---:|']
        plot=[]
        for condition in ('seed_baseline','fixed_tool','seed_repeat'):
            for family,record in result[condition].items():
                lines.append(f'| {condition} | {family} | {record["successes"]}/{record["n_total"]} | {record["solver_score"]:.4f} |')
                plot.append((condition,family,record['solver_score']))
        for condition,rows in [('untrained',result['untrained'])]+list(result.get('trained_evaluation',{}).items()):
            if not isinstance(rows,list):
                lines+=['',f'{condition} 独立后测未运行：{json.dumps(rows,ensure_ascii=False)}。'];continue
            for family in ('maze','count_primes'):
                chosen=[r for r in rows if r['family']==family]
                if not chosen:continue
                successes=sum(r['evaluation'].get('successes',0) for r in chosen);actual=sum(r['evaluation'].get('n_total',0) for r in chosen)
                valid=sum(r['status']=='ok' for r in chosen);mean=statistics.mean(r['solver_score'] for r in chosen)
                lines.append(f'| {condition} ({valid}/{len(chosen)}可运行候选) | {family} | {successes}/{actual} | {mean:.4f}（失败候选计0） |')
                plot.append((condition,family,mean))
        lines+=['', 'Task score来自原grader；能解析、能编译、能运行或得到有效性奖励，均不等同于答对或相对seed改进。候选不按heldout成绩筛选；同一2题反复使用，不能把所有候选×题当成独立样本。',
                '', '每族只有2个独立问题；seed另重复1轮仅能提供极粗的执行波动观察，不能可靠估计方差或给出算法显著性结论。未将oracle best-of-N当部署效果。',
                '', '## 配对训练组与有效梯度', '', '| 算法 | 奖励 | 非零A/候选 | 实际更新 | 梯度范数(clip前) |', '|---|---|---:|---:|---:|']
        for method in ('grpo','rloo'):
            x=result.get('training',{}).get(method)
            if not x:lines.append(f'| {method} | 未执行 | 缺失 | 未执行 | 缺失 |');continue
            lines.append(f'| {method} | {x["rewards"]} | {x["nonzero_advantages"]}/{x["group_size"]} | {int(x["updated"])} | {x.get("gradient_norm_before_clip","未反向")} |')
        lines+=['','停止/结论标记：`'+str(result.get('stop','bounded pilot complete'))+'`。',
                '', 'GRPO使用sample-std标准化、token级ratio/clip0.2与负优势dual_clip3、token-mean；RLOO使用其他样本均值基线、完整序列logp求和后组平均，不做长度归一化/clip。两者KL=0、无critic、各组只更新一次，旧缓存绑定基座/采样/adapter/prompt/响应。全同奖精确返回0，不造信号。',
                '', '重要识别限制：在同一初始组且ratio=1时，两种完整组梯度仅差正的标量：g_RLOO/g_GRPO=(std+1e-6)*total_completion_tokens/(K-1)。因此一轮、相同AdamW/梯度裁剪主要检查工程和尺度，无法区分长期算法效率。裁剪在单次on-policy更新前通常不激活；不能据此称PPO稳定性已得到验证。',
                '', '## One-step / Two-step','',str(result['two_step']),
                '', '没有两步结果，不推断已证明局部最优。正式比较需要第二次修改只见公开feedback，并为独立重复one-step安排相同总执行预算。']
        dump(B/'PLOT_DATA.json',[{'condition':c,'family':f,'task_score':s} for c,f,s in plot])
        try:
            import matplotlib;matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,axes=plt.subplots(1,2,figsize=(11,4))
            for ax,family in zip(axes,('maze','count_primes')):
                rows=[(c,s) for c,f,s in plot if f==family];ax.bar(range(len(rows)),[x[1] for x in rows]);ax.set_xticks(range(len(rows)),[x[0] for x in rows],rotation=35,ha='right');ax.set_ylim(0,1);ax.set_title(family+' (2 unique questions)');ax.set_ylabel('Task score')
            fig.suptitle('Adapted pilot, descriptive only; no algorithm significance claim');fig.tight_layout();fig.savefig(B/'PILOT_TASK_SCORES.png',dpi=160);plt.close(fig)
        except Exception as e:dump(B/'PLOT_FAILURE.json',{'error':repr(e)})
    updates=counts.get('updates',0)
    verdict='STOP' if sup['returncode'] else 'MODIFY'
    lines+=['','## 研究判断与下一步', '',f'**{verdict}**：本轮实际任务更新数={updates}。'+('基础设施/数值失败后停止，未重试。' if sup['returncode'] else '本轮规模只足以检查协议、梯度和初步信号。'),
            '', '- RLOO是否产生有效任务梯度：以真实TRAINING和REAL_GRADIENT_GATE记录为准；CPU合成梯度不作证据。未执行或零更新时不能回答“优于未训练Proposer”。',
            '- 是否胜过Executor随机波动：当前题量/重复数不足以可靠确认，不将平均数差异称稳定收益。',
            '- 算法对比：一组/一更新不足以估计学习效率；原版SFT初始化、模型大小、长输出和固定数据缺失构成重大外推限制。',
            '- 下一步先解决实际阻断项，再另行冻结预算；不因负结果自动调奖励、扩采样、换题、训练或恢复本次运行。',
            '- ACL标准：当前不是可投稿的有效性证据；需要可执行修改、独立任务收益/救回与回归、跨任务多seed和等预算重复验证。',
            '', 'GLM实际用于两个独立开发审查；未读本地文件、未执行测试、未接触独立测试答案。采纳点均本地核验；工具不暴露usage/金额，故token与费用标缺失，不声称已测得提效。',
            '', '## 可复现产物','', '参见RUN_COMMANDS.md、CONFIG.json、IMPLEMENTATION_v2.json、DATA.json、CPU测试/JUnit、real_execution原始日志与CHECKPOINT_MANIFEST.json。模型/optimizer .pt只保存在本地，清单给出哈希；GitHub是否上传以发布清单为准。']
    (B/'EXPERIMENT_RLOO_REPORT.md').write_text('\n'.join(lines)+'\n')
    print('Report written:',B/'EXPERIMENT_RLOO_REPORT.md')

if __name__=='__main__':main()
