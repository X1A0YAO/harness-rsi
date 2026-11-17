"""No model/API calls: cumulative audit and zero-credit training diagnosis."""
import ast,json,math
from collections import Counter
from fm_common import B,ROOT,read,save,sha
from seal_resume import verify_seal,OLD
from summarize import records
from policy_core import advantages,coefficients
def main():
    verify_seal();out=B/'real_execution';run=read(out/'RUN_STATUS.json');oldrun=read(OLD/'real_execution/RUN_STATUS.json');q=read(out/'QWEN_FINISH.json');oldq=read(OLD/'real_execution/QWEN_FINISH.json')
    assert run['status']=='STOP_NO_EFFECTIVE_UPDATE' and run['actual_updates']==0
    rows=records(out/'COMBINED_PIPELINES.jsonl');new=records(out/'PIPELINES.jsonl');prior=records(OLD/'real_execution/PIPELINES.jsonl');assert len(rows)==352 and len(new)==142
    assert all({k:v for k,v in r.items() if k!='origin_run'}==p for r,p in zip(rows[:210],prior))
    assert sum(r['phase']=='round1' for r in rows)==256 and len({(r['executor'],r['task_id'],r['label']) for r in rows if r['phase']=='round1'})==256
    assert sum(r['phase']=='round1' for r in new)==78 and sum(r['phase']=='support' for r in new)==0
    assert run['new_logical_stage_requests']=={'qwen':140,'glm':144} and run['new_GLM_actual_attempts']==144 and run['new_network_retries']==0
    assert all(r['cleanup_confirmed'] for r in run['cleanup'].values())
    assert records(B/'glm_execution/EVENTS.jsonl')[-1]['cleanup_confirmed']
    assert q['attempts']['model_loads']==1 and q['attempts']['optimizer_step_attempts']==0 and q['counters']['updates']==0 and q['counters']['parameter_backwards']==3
    cp=read(B/'qwen_execution/LAST_STATE_MANIFEST.json');assert cp['parameter_sha256']==read(B/'INITIAL_CHECKPOINT.json')['parameter_sha256'] and cp['optimizer_state_entries']==0
    assert sha(ROOT/cp['path'])==cp['file_sha256']
    h=q['checks']['base_tensor_and_quant_state_sha256_before'];assert h==q['checks']['base_tensor_and_quant_state_sha256_after']==oldq['checks']['base_tensor_and_quant_state_sha256_after']
    groups=[read(p) for p in sorted(out.glob('TRAIN_GROUP_*.json'))];assert len(groups)==16
    for g in groups:
        assert not g['updated'] and len(set(g['rewards']))==1 and g['advantages']==advantages(g['rewards'])==[0.,0.,0.,0.] and coefficients(g['actions'],g['rewards'])=={}
    counts=Counter(i for g in groups for i in g['indices']);diverse=[g for g in groups if len(set(g['indices']))>1]
    training=[r for r in rows if r['phase']=='train'];assert len(training)==64 and len({(r['task_id'],r['label']) for r in training})==64
    versions={g['behavior']['parameter_sha256'] for g in groups};assert versions=={cp['parameter_sha256']}
    context_same=all(g['behavior']['context_sha256']==read(out/f'POLICY_P0_{g["episode"]}_{g["executor"]}.json')['context_sha256'] for g in groups)
    max_energy=max(abs(x-y) for g in groups for xs,ys in zip(g['behavior']['energies'],read(out/f'POLICY_P0_{g["episode"]}_{g["executor"]}.json')['energies']) for x,y in zip(xs,ys))
    events=records(out/'EVENTS.jsonl');minimum=min(r['headroom_GiB'] for r in events if r['type']=='HOST_SAMPLE')
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    audit={'status':'PASS_RESUMED_RUN_AND_ZERO_SIGNAL_AUDIT','experiment_status':run['status'],'complete_query_tasks':64,'restored_completed_rows':210,'new_round1_pipelines':78,'new_training_candidate_pipelines':64,'successful_combined_pipelines':352,'new_Qwen_requests':140,'new_GLM_attempts':144,'cumulative_Qwen_requests':352,'cumulative_GLM_attempts':359,'cumulative_all_Executor_attempts':711,'new_network_retries':0,'old_failed_GLM_attempts':7,'new_model_loads':1,'cumulative_model_loads':2,'new_artificial_backwards':3,'cumulative_artificial_backwards':6,'task_backwards':0,'actual_updates':0,'nonzero_advantages':0,'advantages_N':64,'all_equal_reward_groups':16,'single_action_groups':16-len(diverse),'diverse_action_groups':len(diverse),'sampled_action_counts':{str(i):counts[i] for i in range(5)},'correct_candidate_outcomes':sum(sum(g['rewards']) for g in groups),'candidate_outcomes_N':64,'training_strict_valid':sum(r['strict'] for r in training),'mean_expected_unique_actions_K4':sum(sum(1-(1-p)**4 for p in g['behavior']['probabilities']) for g in groups)/16,'mean_expected_single_action_group_probability':sum(sum(p**4 for p in g['behavior']['probabilities']) for g in groups)/16,'policy_context_same_as_frozen_P0':context_same,'fresh_vs_saved_P0_max_energy_difference':max_energy,'unchanged_P0_parameter_sha256':cp['parameter_sha256'],'optimizer_state_entries_final':0,'base_sha256_same_across_both_attempts':h,'cumulative_GLM_known_tokens':run['cumulative_GLM_observed_tokens'],'GLM_failure_usage_unknown':7,'seconds_this_resume':run['seconds'],'seconds_both_attempts':oldrun['seconds']+run['seconds'],'all_owned_processes_exited':True,'minimum_observed_commit_headroom_GiB_this_resume':minimum,'P1_created':False,'round2_executed':False,'additional_model_or_API_calls_in_audit':0}
    save(B/'POSTFLIGHT.json',audit)
    save(B/'PLOT_STATUS.json',{'status':'CSV_AND_TABLE_AVAILABLE','actual_learning_updates':0,'files':['final_summary/TRAINING_CURVE.csv'],'matplotlib_in_existing_round1_and_system_python':False,'new_dependencies_installed':False,'interpretation':'Attempt/reward diagnostics only; no parameter learning curve exists because0task updates'})
    stats=read(B/'final_summary/ANALYSIS.json');costs=read(B/'final_summary/COST_AUDIT.json')
    totals={ex:{name:sum(v[name] for k,v in costs['per_condition'].items() if "'"+ex+"'" in k) for name in ('input_tokens','output_tokens','stage_attempts','attempts_without_token_usage')} for ex in ('qwen','glm')}
    cumulative={k:oldq['counters'][k]+q['counters'][k] for k in q['counters']}
    save(B/'CUMULATIVE_COST.json',{'per_Executor_completed_stage_tokens':totals,'Qwen_root_counters_both_attempts':cumulative,'GLM_known_total_tokens':run['cumulative_GLM_observed_tokens'],'GLM_failure_usage_unknown':7,'monetary_cost':None,'source':'old+new actual receipts, including old failed requests','new_model_or_API_calls':0})
    lines=['# 从断点恢复的64题双Executor / One-Step RLOO实验报告','',
    '**64题第一轮已完成；16个预定训练组已完成；因全组零优势，按事前规则STOP_NO_EFFECTIVE_UPDATE。实际权重更新0，未生成P1，未启动第二轮。建议MODIFY，不追加训练。**','',
    '## 恢复与隔离','',
    '本次依据用户“从断点处继续”授权，在新目录追加。复用旧210条完成记录（support32、R1 178），包括所有错答案；只补R1缺失78条（Qwen38、GLM40），未重抽题、未重新选择P0、未重跑已完成条件。原失败pipeline211及7次ECONNRESET保留，第一次恢复操作为同一未完成GLM BASE pipeline，两请求成功后才加载GPU。旧失败报告保持历史原样，新报告汇总完整结果。','',
    '数据仍为GSM8K train的固定64 query、独立32 support与16训练题，采样seed20261117；官方test未用。Proposer P0仍是v6六次真实更新后的同一Qwen3-1.7B LoRA，参数hash a27c6605d81a1c08de5df2e572a53e3cd6beba0d9a46cc2dd1b11458777ad614，不是原始base。两个Executor各自的2题support反馈按8个episode复用，所有P0选择在原query前已封存。本次人工gate后新训练评分与旧P0 context一致，参数与量化基座hash跨批次一致。','',
    '64题答案和逐题结果未进入Proposer训练、动作搜索或checkpoint选择。原K4 IID on-policy、binary strict reward、lr1e-5 AdamW空历史、clip1、最多16组/16更新等规则未改。恢复只改变去重、预算与持久化/清理工程，并用P0字节hash复用固定控制，避免多做96次冗余评分。','',
    '## 第一轮完整64题（runnable / 格式 / 正确性分开）','',
    '256条评价pipeline均完整，四组review严格数字格式均64/64合法；未把执行成功当任务成功。','',
    '|Executor|BASE正确|P0正确|P0−BASE|rescue|regression|','|---|---:|---:|---:|---:|---:|',
    '|Qwen3-1.7B|43/64（67.2%）|39/64（60.9%）|−4/64（−6.25pp）|5|9|',
    '|GLM-5.3|63/64（98.4%）|63/64（98.4%）|0/64|0|0|','',
    'Qwen的8-episode簇bootstrap（seed64042，10000次）95%差值区间为[−14.06pp,+1.56pp]，跨0，不能宣称可靠负效应或正效应。GLM所有观测配对差为0，经验bootstrap退化为[0,0]，**不代表总体等效或服务无噪声**。每条件只有一次query执行，不能从本数据精确估计GLM随机方差。分条件Wilson、逐题配对与错误ID见round1_summary/ANALYSIS.json。','',
    'P0在16个Executor×episode情境的argmax均为动作1（仅draft QUANTITIES），来源是实际模型序列评分，不是硬编码；但没有展示离散选择随支持情境改变。完整分布/熵有差异，不能据此推断有效反馈利用。本地5次救回同时伴随9次回归，不能只展示救回。GLM接近当前任务集饱和，没有观测到该固定修改的改善。','',
    '## RLOO真实训练信号','',
    '|项目|实际结果|','|---|---:|',
    '|预定/完成训练组|16/16（Qwen8、GLM8）|','|每组候选|4个IID、有放回|','|候选执行|64个，16道独立训练题|',
    f'|严格格式合法|{audit["training_strict_valid"]}/64|',
    '|正确候选执行|56/64（87.5%）|','|组内全同奖|16/16（100%）|','|非零Advantage|0/64（0%）|','|实际任务反向 / optimizer.step|0 / 0|','|最终Adam状态条目|0|','',
    '奖励并非全零：2组全部失败、14组全部成功；但每个同状态候选组内部没有差别。RLOO A_i=r_i−其余3项均值，故64个A_i均精确为0，所选序列系数也全0；这些组跳过反向及Adam step，防止历史或权重衰减制造伪更新。','',
    '|动作|采样次数/64|','|---|---:|']
    names=['No-op','仅draft QUANTITIES','仅draft EQUATION','仅review RECOMPUTE','仅review UNITS']
    for i,name in enumerate(names):lines.append(f'|{name}|{counts[i]}|')
    lines+=['',f'10/16组四次都采到同一动作；6/16组含不同动作，但奖励仍一样。90.6%的样本为QUANTITIES，只有No-op5次、EQUATION1次，两种review修改从未采到。基于各组实际π，K4预期独特动作数平均{audit["mean_expected_unique_actions_K4"]:.3f}，四次同动作概率平均{audit["mean_expected_single_action_group_probability"]:.1%}。这是日志支持的候选集中和已观测奖励无差别，不是证明未采样动作无效。','',
    '|组|Executor|动作索引|奖励|真实更新|','|---|---|---|---|---:|']
    for g in groups:lines.append(f'|{g["group"]}|{g["executor"]}|{g["indices"]}|{g["rewards"]}|0|')
    lines+=['','动作索引0..4对应上表。各组完整reward/advantage/logprob、行为版本、entropy、RNG前后状态和唯一候选流水保留。final_summary/TRAINING_CURVE.csv提供真实尝试轨迹；由于0次任务更新，不能把跨情境的奖励/熵起伏写成学习曲线。现有环境无matplotlib，未新增绘图依赖；数值与表格完整保存。','',
    '## 数学、数值和权重审计','',
    '沿用已通过625组穷举解析梯度验证（最大误差1.5266e−16）的同一五动作/K4代码，实际Torch/PEFT角色证据保留。恢复CPU有1082个断言检查及8项真实进程取消/状态持久化检查，均0 GPU/真实API。本次NF4人工零更新gate通过，relL2=0、cos≈1，测试梯度清理；跨两次运行共6次人工gate反向，**不是任务学习反向**。','',
    f'最终完整checkpoint的参数hash仍为{cp["parameter_sha256"]}，与P0相同，Adam状态为空。最终状态含LoRA、优化器和Torch RNG；每次采样前已保存父进程RNG，持久化没有伪造P1。真实RLOO任务梯度没有被计算，因为系数全零；不能把“人工梯度通路通过”当作“任务上学到了东西”。','',
    '第二轮准入要求至少一次有效任务更新，本次不满足。因此不把相同P0改名P1，不追加384条第二轮pipeline，也不重采样直到有奖励差异。RLOO优于P0、优于GRPO、学习效率或长期信用分配均未建立；Two-step没有执行。','',
    '## 成本、复现和限制','',
    f'本次新增142条完整pipeline（R1补78＋训练64）；Qwen请求140、GLM请求144，0新重试，耗时{run["seconds"]:.2f}秒（32.3分钟）。两次合计352条完整pipeline、711次实际Executor请求：Qwen352，GLM359（352完成＋旧7次连接失败）。共2次模型加载，每批1次；实际任务更新0。','',
    f'GLM本次已知45683 tokens，累计已知115472；旧7次失败usage未知，cost=null，不能报货币费用或当免费。Qwen累计生成24380 tokens，根forward24604，根输入193663（含Proposer评分），teacher评分224；不是精确FLOPs。分阶段/条件成本见final_summary/PER_CONDITION_COST.csv与CUMULATIVE_COST.json。','',
    'Qwen是固定NF4基座、禁用Proposer adapter、greedy512/64；GLM保持已验收final-message合同、reviewer system、文本角色与4096 cap，seed不可控。跨模型原分数不是等token/时间能力对比；同pipeline次数也不等于同生成长度。恢复跨两个采集时段，服务可能非平稳；日志保留batch来源与时间，不把旧失败抹去。','',
    '两个新专属进程与内部bridge退出均已确认；基座tensor/quant状态前后及跨批次一致。没有OOM或依赖失败。原目录完全保留，IMPLEMENTATION绑定新代码和旧证据。完整日志按清单归档，所有本地.pt保留并发布路径/hash；远端是否包含大权重须看checkpoint清单，不能声称未上传的二进制已在GitHub。','',
    '## 研究判断与下一步','',
    '**MODIFY。当前不能证明Proposer学到了更好策略；事实上本轮没有任何权重学习。** 固定P0修改在本地观测上不如BASE，在GLM上无观测收益。关键已证实阻碍是本预算内的组内信用全为零，且采样高度集中；不是反向通路错误，也不能据此判定模型没有学习能力。','',
    '尚无实测真实任务梯度方差，不把零梯度样本解释成低方差/高效率。没有5动作完整反事实收益表，精确策略期望收益仍缺失；不能把贪心正确率冒充精确期望。训练只16组、单seed、有限菜单，不能断言增加步数必然有用或RLOO算法失效。','',
    '下一步优先核查未覆盖动作是否能提供可区分收益，再决定如何改善采样覆盖；应使用独立支持/训练数据和预先固定的极小预算，不动64题来挑方法，不改奖励制造正结果。本次到此停止，不重新加载、不追加API、不延长训练。以ACL标准，现有有效性证据不足，但这个完整零信用结果可用于明确后续假设与失败边界。','']
    with (B/'EXPERIMENT_RLOO_REPORT.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    print(json.dumps({'status':audit['status'],'action_counts':dict(counts),'groups_same_rewards':16,'actual_updates':0,'old_and_new_parameter_hash_identical':True,'cumulative_Executor_attempts':711,'new_API_in_audit':0}))
if __name__=='__main__':main()
