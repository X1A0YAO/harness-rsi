"""Completed-prefix paired description; missing outcomes remain missing."""
import collections,csv,json,math,random,shutil
from fm_common import B,ASSETS,read,save
from fm_engine import NAMES
from analyze import quantile
def main():
    o=B/'real_execution';a=read(B/'ANALYSIS.json');failure=read(o/'worker_failure.json')
    pipes=[read(p) for p in sorted(o.glob('pipeline_*.json'))];qs=[p for p in pipes if p['purpose']=='eval_query']
    by={name:{p['task_id']:int(p['score']['correct']) for p in qs if p['label']==name} for name in NAMES}
    evaluation={name:{'completed':len(rows),'correct':sum(rows.values()),'strict':sum(p['score']['strict'] for p in qs if p['label']==name),'missing_of64':64-len(rows),'accuracy_on_executed':sum(rows.values())/len(rows) if rows else None,'full64_accuracy_bounds':[sum(rows.values())/64,(sum(rows.values())+64-len(rows))/64]} for name,rows in by.items()}
    episodes=read(ASSETS/'EVALUATION_EPISODES.json');paired={}
    for left,right in [('terminal_full','initial_full'),('terminal_full','H0'),('terminal_full','terminal_masked'),('initial_full','initial_masked')]:
        keys=sorted(by[left].keys()&by[right].keys());rescues=[k for k in keys if by[left][k]>by[right][k]];regress=[k for k in keys if by[left][k]<by[right][k]]
        complete=[e for e in episodes if set(e['query_ids'])<=set(keys)]
        deltas=[sum(by[left][k]-by[right][k] for k in e['query_ids'])/8 for e in complete]
        rng=random.Random(42);boots=[sum(rng.choice(deltas) for _ in deltas)/len(deltas) for _ in range(20000)] if deltas else []
        n=len(rescues)+len(regress);m=min(len(rescues),len(regress));net=len(rescues)-len(regress)
        paired[left+'_minus_'+right]={'common_n':len(keys),'tasks':keys,'left_correct':sum(by[left][k] for k in keys),'right_correct':sum(by[right][k] for k in keys),'rescues':rescues,'regressions':regress,'net':net,'common_task_delta':net/len(keys) if keys else None,'unobserved_pair_n':64-len(keys),'conservative_full64_delta_bounds':[(net-(64-len(keys)))/64,(net+(64-len(keys)))/64],'complete_episodes':[e['episode'] for e in complete],'complete_episode_deltas':deltas,'complete_episode_bootstrap_percentile95':[quantile(boots,.025),quantile(boots,.975)] if boots else None,'exact_item_McNemar_p_unadjusted':min(1.,2*sum(math.comb(n,j) for j in range(m+1))/2**n) if n else 1.,'limitations':'Time-censored fixed prefix, not full64 or unbiased sample. Bootstrap only complete episodes, few clusters; [0,0] does not establish population equivalence. Item McNemar assumes independence; secondary unadjusted.'}
    shutil.copyfile(B/'REPORT.md',B/'REPORT_GENERATED_INCOMPLETE.md');shutil.copyfile(B/'ANALYSIS.json',B/'ANALYSIS_GENERATED_INCOMPLETE.json')
    a.update(evaluation=evaluation,paired=paired,counter=failure['counters'],failure=failure,evaluation_complete=False,cleanup_at_original_closeout='UNCONFIRMED',postflight=read(B/'POSTFLIGHT_PROCESS_OBSERVATION.json'))
    (B/'ANALYSIS.json').write_text(json.dumps(a,indent=2,allow_nan=False))
    complete_all=[e['episode'] for e in episodes if all(set(e['query_ids'])<=set(by[n]) for n in NAMES)]
    save(B/'PARTIAL_PAIRED_RESULTS.json',{'evaluation':evaluation,'paired':paired,'all_five_complete_episodes':complete_all,'not_a_completed64_query_experiment':True})
    lines=['# 64题评价修复版：三小时时限停止，部分结果','',
      '**STOP本次执行；64题五组评价未全部完成。** 本轮冻结角色修复没有复发：32个support请求后成功恢复adapter，192次评分与全部32项策略选择已封存。最终因预定时限终止，不重试。','',
      f'实际完成{len(pipes)}条两阶段pipeline，其中support16条、query{len(qs)}条。557个Executor请求尝试、556份完整响应；最后一个请求被中止。0反向、0optimizer构造/更新、0付费API。','',
      '## 已执行题目的成绩与缺失范围','',
      '|策略|已执行题数|正确数|严格合法数|未执行/64|完整64准确率合法界限|','|---|---:|---:|---:|---:|---|']
    for name,r in evaluation.items():lines.append(f'|{name}|{r["completed"]}|{r["correct"]}|{r["strict"]}|{r["missing_of64"]}|{r["full64_accuracy_bounds"]}|')
    lines+=['','上述正确数不可写成已经完成的“正确/64”。界限只将缺失二值奖励视为未知，并非补标签。不同策略的已执行题集合不全相同，只用共同题做配对。',
      f'五策略均完整执行的episode为{complete_all}；共{8*len(complete_all)}道query。原定64题仍全部记录于assets，旧8题未混入。','',
      '|预声明比较（左−右）|共同题数|左正确|右正确|救回|回归|净题数|完整episode数|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,r in paired.items():lines.append(f'|{n}|{r["common_n"]}|{r["left_correct"]}|{r["right_correct"]}|{len(r["rescues"])}|{len(r["regressions"])}|{r["net"]}|{len(r["complete_episodes"])}|')
    lines+=['','主比较为terminal_full−initial_full，其余为次比较；逐题救回/回归ID和原始输出保留在PARTIAL_PAIRED_RESULTS.json、PAIRED_OUTPUTS.csv及raw pipeline。','',
      '## 训练增益与不确定性','',
      '初始与v6终点full策略在全部8个预定support episode的贪心配置相同（7个QUANTITIES+BASE，1个BASE+BASE）。这说明这6次更新没有改变这些episode上的贪心配置。已执行的同题同配置输出逐token核验一致；不能把其相同得分当作训练提升。',
      '概率/熵仍有变化，全部32份策略及16项初始−终点比较在ANALYSIS和POLICY_TABLES.md。没有九格反事实，精确策略期望收益缺失，不能因贪心同分就断言完整分布没有变化。','',
      '|比较|完整episode bootstrap95%|题级McNemar p（辅助）|完整64差值保守界限|','|---|---|---:|---|']
    for n,r in paired.items():lines.append(f'|{n}|{r["complete_episode_bootstrap_percentile95"]}|{r["exact_item_McNemar_p_unadjusted"]}|{r["conservative_full64_delta_bounds"]}|')
    lines+=['','bootstrap为预定seed42、20000次episode簇重采样，仅纳入每个比较完成的完整episode；不把部分episode凑成独立任务。簇少、时限截尾可能与题长/难度相关，不能把完成前缀当无偏64题估计。退化[0,0]只反映样本无差异，不是总体等价证明；题级McNemar独立性假设不满足时仅辅助描述，次比较未作多重检验校正。缺失部分的保守界限不利用同配置的确定性推断填分。','',
      '## 资源、失败与清理限制','',
      f'模型加载一次，实际计数{failure["counters"]}；模型墙钟{a["wall"]["global_elapsed_seconds"]:.3f}秒。原预算672请求、192评分、三小时、512MiB；未临时扩时、跳过重复配置或追加推理。输入/生成token及显存/内存明细见COSTS.json。最后一条请求无response，其已尝试root调用仍计入trace；39649输出token只是完整响应的总量。',
      '预算估算不足：依据旧吞吐预期约两小时，但本轮含长输出及记录/监控开销，三小时仍未完成。终止栈位于逐次guard的目录体积扫描；没有性能对照，不能断言该扫描是唯一原因或把延时全归因于模型计算。日志请求时长可作后续只读性能分析。',
      '原supervisor记录STOP_CLEANUP_UNCONFIRMED，不能将其改写成正常清理成功。事后独立只读/proc观察没有匹配旧worker/进程组；当时WSL uptime比旧运行更短，不能反推在原宽限内清理已确认。保留原清理信号和状态。终点base/quant checksum和fresh最终内存快照缺失；源初始/终点adapter文件SHA事后仍一致。','',
      '## 研究判断与下一步','',
      '当前不能提供完整64题收益结论；已执行配对未支持6次更新带来的贪心增益，封存配置也未改变。本轮没有新的权重训练，不追加补跑。','',
      '**STOP本次执行；MODIFY后续验证设计。** 研究目标仍是同等总预算下提高Proposer的独立Harness改进能力，当前未证实。下一阶段仅提交可审核的RLOO/强搜索公平对照提案，不自动执行。有限菜单/单H0结果不包装为自由代码编辑、跨父Harness泛化或论文贡献。','']
    (B/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')
    with (B/'POLICY_TABLES.md').open('x',encoding='utf8') as f:
        f.write('# 封存策略的配置、概率和熵\n\n以下32项在query开始前全部封存，虽评价时限中止，策略评分本身已完成。\n\n|episode/策略|动作|两slot概率|两slot熵|\n|---|---|---|---|\n')
        for r in a['choices']:f.write(f'|{r["episode"]}/{r["policy"]}|{r["actions"]}|{r["probabilities"]}|{r["entropy"]}|\n')
        f.write('\n配置频率：'+str(a['configuration_frequency_by_episode'])+'。\n\n初始终点同配置比例：'+str(a['initial_terminal_same_configuration_fraction'])+'。\n')
    print(json.dumps(evaluation));print('Paired',[(k,v['common_n'],v['net']) for k,v in paired.items()])
if __name__=='__main__':main()
