"""Generate a factual report from closed run artifacts; no model imports."""
import json
from pathlib import Path

B=Path(__file__).resolve().parent
def read(p): return json.loads(p.read_text())
def fmt(x): return '缺失' if x is None else f'{x:.6g}'

def main():
    a=read(B/'ANALYSIS.json'); audit=read(B/'AUDIT.json')
    o=B/'real_execution'; completed=a['status']=='COMPLETE'
    steps=[read(p) for p in sorted(o.glob('step_*.json'))]
    updated=[s for s in steps if s['update'].get('parameter_hash_after')]
    u=len(updated); rows=a['training_rows']; costs=a['costs']; gate=a['gate']
    n=len(rows)*4; zero=sum(r['zero_advantage_items'] for r in rows)
    lines=['# v6：覆盖与任务信用修复后的有界 LoRA 小试','',
      f'执行状态：**{a["status"]}**。实际完成 **{u} 次 optimizer.step()**；人工数值 gate 反向与任务更新分别统计。',
      '本轮自身就是已授权的 1.7B Proposer 权重实验；结束后不另开同名或改名的重复训练。','',
      '## 闭环结果','',
      f'- 四候选覆盖：已完成 {len(rows)} 组，每组不同联合动作数见下表；累计见到 {len(audit["all_observed_joint_actions"])} 个配置。',
      f'- 任务信号：{zero}/{n} 个中心化奖励为零；真实成功更新 {u} 次。',
      '- 独立终点评价：'+('五策略×8题全部完成，使用唯一固定终点。' if completed else '执行未成功收尾；已采集的评价见ANALYSIS，缺失项不推测。'),
      '- 代码修复、测试梯度、真实权重学习、独立收益是四类证据，不能相互替代。','',
      '## 数据是否没有区分度','',
      '旧4题×9配置开发网格中，01330全对、01438全错；03497有配置回归、03610有特定配置救回。'
      '因此“所有数据没有区分度”不成立。v5只采同一配置，不能区分候选覆盖与题目平坦。',
      '本轮只把训练池03233换成已见开发题03610。8组reward对固定交替(03610,01330)和(03497,01438)，'
      'support按ID哈希从组内剩余题中选取。开发观察决定课程，存在明确选择偏差，训练成绩不代表自然分布。',
      '旧72请求网格是已支付的历史数据；本轮每个候选两道题均重新执行，无新预算外采集、无旧奖励填格。'
      '03610历史曾是query，但早已公开用于开发，不再作为独立测试。',
      '评价沿用原4support+8query的固定哈希预留和去重规则，数据版本/题ID/文本哈希见assets和DATA_AUDIT.json。'
      '未按当前方法输赢选评价题。CPU fixture在封存后读取gold仅用于模拟流程；真实query到终点和策略封存后才评分。',
      '同时改变行为覆盖和开发课程，当前小试不是二因素消融，不能分别量化二者对最终收益的贡献。','',
      '## 采样、估计器与准入','',
      '每组均匀抽取九配置中的四元素子集，q(S)=1/126；单项包含概率4/9、成对包含概率1/6。'
      '保持原联合目标策略p和正确率奖励，以(8/3)Σ p_i(R_i−样本均值)∇log p_i估计原策略期望梯度。'
      '这不是IID LOO，也不是把G2校正套给G4。完整slot归一化梯度包含在六energy的detach系数中。日志沿用behavior字段名保存更新前目标策略p的缓存；实际采样分布是proposal字段中的均匀子集q，二者不能混同。',
      'CPU验证：512奖励表×4策略×126子集，共258048个估计器实例；另有有限差分和128例实际CPU损失autograd对照。'
      '常数奖励、精确边界概率、强集中策略、缺失有限总体修正负对照均纳入。数学无偏指保留平局/零样本在内的、裁剪前原始梯度估计；不等同于只挑非零组后的条件均值，也不意味着clip或Adam参数更新本身无偏。数学无偏不等于方差小，也不保证短程收益提升。',
      f'真实gate：passed={None if gate is None else gate["passed"]}；relative L2={fmt(None if gate is None else gate.get("relative_l2"))}，'
      f'cosine={fmt(None if gate is None else gate.get("cosine"))}。沿用严格确定性及原rel≤0.001/cos≥0.999999等门槛。测试梯度清理，人工系数不更新参数。',
      '69项worker CPU流程控制通过；CPU虚拟更新不是模型训练。365个来源在运行前冻结，事后审计再次核对。','',
      '## 每组真实学习记录','',
      '|组|不同动作|四个奖励|零中心化奖励|原始梯度范数|参数变化范数|实际更新|',
      '|---:|---:|---|---:|---:|---:|---|']
    for r in rows:
        lines.append(f'|{r["group"]}|{r["unique_joint_actions"]}|{[r[f"reward{i}"] for i in range(4)]}|{r["zero_advantage_items"]}|{fmt(r["raw_gradient_norm"])}|{fmt(r["update_norm"])}|{not r["skipped_zero_task_credit"] and r["raw_gradient_norm"] is not None}|')
    lines+=['','零信用组跳过step，避免仅由Adam历史推动参数。非零任务梯度须有限且非零，更新后须参数hash和范数改变。'
            'TRAINING_CURVE.csv是不同上下文、交替课程下的训练采样轨迹，不是独立验证学习曲线。',
            '绘图依赖matplotlib在现有Python环境缺失，本轮保留完整CSV/JSON数值轨迹，未安装依赖或生成PNG；见PLOT_STATUS.json。梯度范数、裁剪、Adam一二阶矩范数和更新方向点积均存于step日志；没有跨重复独立梯度样本，不能据这些范数宣称实测梯度方差降低。','']
    if updated:
        lines += ['首个更新前参数SHA：`'+updated[0]['update']['parameter_hash_before']+'`。',
                  '最后成功更新后参数SHA：`'+updated[-1]['update']['parameter_hash_after']+'`。',
                  '完整初始adapter和终点/失败adapter、optimizer及数值gate梯度保留于原始文件和归档。','']
    if (B/'WEIGHT_AUDIT_CPU.json').exists():
        wa=read(B/'WEIGHT_AUDIT_CPU.json')
        lines += [f'CPU只读权重审计：初始到最终总变化L2={fmt(wa["total_initial_to_final_delta_L2"])}，变化元素{wa["changed_elements"]}/{wa["adapter_parameters"]}，保存的Adam步数={wa["saved_optimizer_steps"]}。没有再次加载语言模型。','']
    lines+=['## 独立评价与反馈利用','']
    if completed:
        lines+=['|策略|正确/8|严格格式/8|','|---|---:|---:|']
        for name,row in a['evaluation'].items():lines.append(f'|{name}|{row["correct"]}|{row["strict"]}|')
        lines+=['','|配对差（左减右）|救回|回归|净正确题数|','|---|---:|---:|---:|']
        for name,row in a['paired'].items(): lines.append(f'|{name}|{len(row["rescues"])}|{len(row["regressions"])}|{row["net"]}|')
        lines+=['','逐题救回/回归ID、相同题对照和配置在ANALYSIS.json及raw pipeline中；masked只在终点评价时屏蔽反馈，没有额外训练分支。',
          'full与masked相同成绩不证明完全没有利用反馈；应同时检查动作和完整概率分布。不同成绩也只提供这8题的干预线索，不能推断泛化机制。','',
          '|episode/策略|draft熵|review熵|所选联合动作|所选联合概率|','|---|---:|---:|---|---:|']
        for p in a['policy_diagnostics']:
            d,r=p['chosen_actions']; prob=p['probabilities'][0][d]*p['probabilities'][1][r]
            lines.append(f'|{p["episode"]}/{p["policy"]}|{fmt(p["entropy"][0])}|{fmt(p["entropy"][1])}|{[d,r]}|{fmt(prob)}|')
        lines+=['','熵单位为nats。同episode、同full/masked条件的初始/终点才是可比变化。参数和概率变化不能自动等同于更好策略；若贪心动作不变，同分也不能证明整个概率分布完全没有变化。'
          'joint_confidence保留错误题上所选联合动作概率；一道联合输出错误不能定位是哪一个组件动作错误。','',
          '本预算没有穷举独立query九格，因此**精确策略期望收益缺失**。ANALYSIS.json仅给已观察格的合法上下界，'
          '未知格不借用开发奖励或假设为0；不把贪心正确率当精确期望。','']
    else:
        lines += ['执行未成功收尾；是否完成全部评价须按原始pipeline及ANALYSIS逐项核对，不填充缺失成绩。失败信息：`'+str(None if a['failure'] is None else a['failure']['error'])+'`。','']
    counter=read(o/'EXPERIMENT_SUMMARY.json')['counter'] if completed else (a['failure'] or {}).get('counters')
    lines+=['## 费用、完整性和局限','',
      f'模型加载尝试{costs["base_load_attempts"]}；完成Executor {costs["Executor_response_files"]}；Proposer评分{costs["Proposer_teacher_completed"]}；'
      f'生成token {costs["Executor_new_tokens_including_EOS"]}；成功任务更新{u}。计数器：`{counter}`。',
      f'总墙钟秒：{fmt((costs["global_elapsed_seconds"] or {}).get("global_elapsed_seconds"))}；最低运行commit余量GiB：{fmt(a["resources"]["min_running_commit_headroom_GiB"])}。',
      '原上限232 Executor/212评分/17反向/16更新/一次加载/60分钟/512MiB；本计划最多8组8更新，预留80 Executor独立评价。'
      '零付费API、零重试、seed42、同一Qwen3-1.7B NF4/QLoRA。没有外部教师标签、SFT、critic、router或其他分支。',
      '正常完成时核对Executor基座tensor/quant状态hash未变，所有Executor调用adapter禁用。失败路径缺失的终点检查在ANALYSIS.json标为缺失。'
      'GPU峰值是loader reset后的观测峰值，不冒充模型加载瞬态峰值。所有owned进程清理状态已审计。',
      '八题和单seed不能给出稳定显著性或跨任务族结论；有限菜单/单H0父配置不是自由代码编辑，也未验证跨父Harness元能力。'
      'v5相关工作修订继续有效，不将冻结Executor训练Proposer或本采样修正宣称为首创。','',
      '## GO / MODIFY / STOP','']
    if completed:
        net=a['paired']['terminal_full_minus_initial_full']['net']
        lines.append(('GO（仅机制可行性）：已经完成真实权重更新及独立评价；收益有初步正向线索，但不足以扩大规模。' if net>0 else
                      'MODIFY：真实权重学习与独立评价闭环已跑通，但训练后full策略没有取得相对初始full的净独立正确题数提升。不能直接进入长训练。'))
    else: lines.append('STOP本次执行；按失败原因决定后续MODIFY。失败不重试，不用人工梯度强行更新。')
    lines += ['本轮结束后停止，不自动扩seed/时长，也不再另开一次重复的权重实验。','']
    with (B/'REPORT.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    print('Saved factual REPORT.md',a['status'],'actual updates',u)

if __name__=='__main__':main()
