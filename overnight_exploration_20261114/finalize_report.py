"""Recount saved evidence and seal the morning report; never imports a model."""
import datetime,hashlib,json
from pathlib import Path
import night_ledger as ledger
N=Path(__file__).resolve().parent;ROOT=N.parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    state=ledger.checked_state()
    if state['active_run'] is not None or len(state['runs'])!=4:raise RuntimeError('Unsettled/incomplete probe accounting')
    names=[r['probe'] for r in state['runs']];results=[read(N/name/'ANALYSIS.json') for name in names]
    for name,r in zip(names,results):
        if r['exit']['status']!='COMPLETE' or r['controller']['status']!='COMPLETE' or r['worker']['updates']!=0:raise RuntimeError('Run audit '+name)
        if read(N/name/'postflight_processes.json')['other_python_workers']:raise RuntimeError('Worker remains')
        impl=read(N/name/'IMPLEMENTATION.json')
        for p,h in impl['source_sha256'].items():
            if sha(ROOT/p)!=h:raise RuntimeError('Pinned source changed '+p)
        archive=read(N/name/'EXECUTION_ARCHIVE.json')
        if sha(N/name/archive['archive'])!=archive['sha256']:raise RuntimeError('Archive changed')
    sums={k:sum(r['worker'][k] for r in results) for k in ('high_level_requests','input_tokens','output_tokens','root_forward_attempts','root_fed_tokens','model_loads','updates','backwards','paid_API_calls','CPU_task_scores')}
    wall=sum(r['exit']['global_elapsed_seconds'] for r in results)
    if sums['high_level_requests']!=state['extra_usage']['high_level_requests'] or sums['output_tokens']!=state['extra_usage']['new_tokens'] or abs(wall-state['extra_usage']['model_wall_seconds'])>1e-8:raise RuntimeError('Global ledger mismatch')
    if sums['input_tokens']+sums['output_tokens']-sums['high_level_requests']!=sums['root_fed_tokens']:raise RuntimeError('Global fed conservation')
    lines=(N/'RESOURCE_LEDGER.jsonl').read_bytes().splitlines()
    for i,line in enumerate(lines[1:],1):
        row=json.loads(line);h=row.pop('record_sha256')
        if row['sequence']!=i or row['previous_line_sha256']!=hashlib.sha256(lines[i-1]).hexdigest() or ledger.digest(row)!=h:raise RuntimeError('Journal chain')
    main_result=read(ROOT/'bottleneck_diagnostics/menu_footer_real_execution_v6/ANALYSIS.json')
    total={k:sums[k]+main_result['worker'].get(k,0) for k in sums}
    total_wall=wall+state['main_diagnostic']['wall_seconds']
    source_paths=[]
    for name in names:
        source_paths += [N/name/p for p in ('ANALYSIS.json','REAL_EXIT.json','CPU_RESULTS.json','EXECUTION_ARCHIVE.json','postflight_processes.json')]
    source_paths += [ROOT/'bottleneck_diagnostics/menu_footer_real_execution_v6/ANALYSIS.json',N/'AUTHORIZATION.json',N/'probe4_draft_anchor_v1/prepare.log',ROOT/'bottleneck_diagnostics/backward_scaling_probe_v1/REPORT.md']
    evidence={'status':'PASS_SAVED_NIGHT_RECOUNT','generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'extra_model_usage':sums,'extra_model_wall_seconds':wall,'main16_plus_extra':total,'combined_model_wall_seconds':total_wall,
      'all_extra_scientific_joint_gates_passed':False,'all_four_model_executions_complete':True,'new_support_query_executed':False,
      'query_utility_missing':True,'no_post_run_model_tokenizer_task_scoring':True,'journal_chain_records_verified':len(lines),
      'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_paths},
      'minimum_observed_extra_headroom_GiB':min(r['min_observed_headroom_gib'] for r in results),
      'recommendation':'MODIFY; STOP further model work in this authorization'}
    dump(N/'MORNING_EVIDENCE.json',evidence)
    text='''# Harness-RSI 晨报：接口救回，任务与训练门槛仍未通过

2026-11-14晚提前完成；本报告对应截至2026-11-15 08:30的有限夜间授权。**总体建议 MODIFY；本轮模型工作 STOP。** 不进入正式真实Harness学习矩阵，不恢复失败六小时训练，不继续第五个探针。完成报告后暂停既有automation，等待审核。

## 实际完成与未完成

原16请求菜单×footer诊断完成，四个额外冻结模型探针均一次执行完成。额外共32请求、473新token（含EOS）、443.676秒（7.395分钟，含准入/校验/加载/收尾），4次模型加载，0反向、0参数更新、0付费API、0GPU重试。原16单独计费：125新token、209.579秒；合计48请求、598新token、653.256秒（10.888分钟）、5次加载。准备、CPU检查、分析及同步耗时不冒充模型墙钟。

预设额外上限为4探针、7200秒、256请求、131072新token、96更新。探针数已耗尽；其他余额不补跑。96更新只是有有效数值门槛时的上限，实际未获通过，不因预算剩余而训练。新support/query条件分支未执行；正式测试/OOD、学习曲线、训练后权重、AdamW修复、Full/Sparse真实梯度与等预算学习结果均缺失。本轮无新权重可保存，旧模型与adapter未改写。

## 主16请求：展示与目标一致性

|条件|合法完整ID|非BASE|输出token|
|---|---:|---:|---:|
|D0F0 原同行菜单+旧footer|1/4|1|57|
|D1F0 ID独立展示|4/4|2|20|
|D0F1 footer明确只返回ID|4/4|4|24|
|D1F1 两者组合|4/4|4|24|

D1F1原门槛通过，draft/review各2个非BASE；不是只把合规率标准降低。展示、footer各8配对中3救回0回归，救回完全重叠，交互−0.75，不能声称组合具有额外加成或统计显著性。D0F0全4条生成ID复现旧日志；非法整项都在合法ID后继续生成冒号说明，全部EOS，未达64token截断。严格整段解析不变，没有前缀挽救或BASE回退。

这个门槛说明这四条stream的接口可修复。它没有测非BASE选项任务效用，没有训练，也没有证明Proposer能力/迁移提升。详见[主诊断报告](../bottleneck_diagnostics/menu_footer_real_execution_v6/REPORT.md)。

## 四个额外探针：格式与内容分开

每条件4题，沿用原四个官方train历史support；同一现有Qwen3-1.7B、seed42、NF4/BF16/SDPA、eval冻结、greedy、冷KV。每次review最多64新token，不改变原严格数值接口及gold metric。新配置联合gate始终是严格接受4/4且正确4/4；工程COMPLETE与科学gate区分。

|探针/唯一因素|对照：严格/正确|处理：严格/正确|处理联合gate|请求/新token/秒|
|---|---|---|---|---|
|1 数值规则复制到system|0/4；0/4|2/4；2/4|FAIL|8 / 288 / 120.809|
|2 两条简单数值格式fewshot|2/4；2/4|4/4；3/4|FAIL|8 / 73 / 101.046|
|3 review BASE→RECOMPUTE|4/4；3/4|4/4；3/4|FAIL|8 / 36 / 106.710|
|4 保留draft→仅清空draft内容|4/4；3/4|3/4；0/4|FAIL|8 / 76 / 115.112|

Probe1基线3条length、1条EOS；规则复制后全部EOS，其中2条EOS仍带解释而被拒，因而不能一概归因于64token截断。Probe2处理全4条EOS且格式合规，说明此有限样本格式阻塞可以改善，但不保证算对。Probe3两臂逐题生成相同答案140、480、1440、7680，无任务增益。Probe4 PRESENT生成ID全部复现Probe3处理；EMPTY给出120、160、带算式的1440、528，均不正确。全部EOS，没有以增加token上限或放宽解析救回。

错误题Sophia吃掉1/6、剩余1200g，所求吃掉重量应为240g；1440g是原总重量。去掉draft仍给出计算总重量的算式，不支持“错误完全由复制旧draft造成”。但EMPTY仍保留DRAFT空标签和提及draft的review指令，删除draft也移除了一次推理上下文，故这个对照不能证明draft本身普遍有益，也不能把失败唯一归为模型容量。只支持固定接口下清空draft在这4题退化。

Probe4预先规定仅新EMPTY达到联合门槛才在同次加载进入8个新pilot题（4support/4query），最大总32请求。实际A未过，B零请求、零评分、未做配置选择。这些题仅做CPU公开问题/模板准备，不等于模型暴露；gold未进入prompt。0/0显示的是没有样本，不是零效用或免费pipeline。

## 便宜对照、反事实与实际成本

Probe3只替换一个review组件，在同一给定旧draft下，4个配对奖励差全0；额外处理臂耗4次review、18新token，整个对照8请求、36新token。这是局部条件效果证据，不能当作完整Harness的Full-LOO/梯度方差：未重跑上游draft、未采样Proposer、没有参数梯度。重复greedy配置的奖励差全0也不能估计随机策略方差。

Probe4清空draft奖励差EMPTY−PRESENT为−1、−1、0、−1，均值−0.75，但这改变流程依赖，超出原仅修改guidance的相同编辑空间。不能把它当作Sparse相对Full信用差异或拿历史draft当免费生成。新题pipeline成本计划严格给PRESENT计draft+review两调用，EMPTY仅review一调用；B未执行，部署成本/效用数值未测。

对预算方案可明确列出一个**计划例子而非实测**：K=2组件、G=4候选、每候选1题、每次完整pipeline L=2个Executor请求，不缓存，父基线费用另计。Outcome需要8请求；Full增加两个组件反事实需24；Sparse增加一个反事实需16。若每臂总评价上限相同，三者能做的更新次数必然不同，不能只比较相同步数。Proposer生成、重放、父评价、缓存生成、无效提议、被拒输出和全部token也要计费；若能共享前缀/中间结果，必须以实际根请求和token记录收益，不能预先白送。

旧CPU矩诊断还表明state采样会改变variance×cost排序；它不替代真实任务学习。新任务中便宜强对照应包含冻结Best-of-N/反思搜索，保留同一支持信息和总评价费，不能只对比弱Outcome基线。当前没有证据证明S-CLOO提高学习效率，也没有证据证明本轮Proposer学到了更好策略。

## 失败、资源和数据完整性

Probe4 v1准备错误地对已保留历史失败文件也做AST，触发旧字典语法错误；没有CPU集成或模型调用。失败版本与prepare.log保留，v2仅对新执行文件AST检查，旧证据继续SHA封存，97项CPU控制通过。其他探针CPU控制分别43/51/59。CPU worker加载字段均为标记的模拟回调，REAL每探针另有一次加载记录。

每轮独立来源pin、既有模型revision与版本检查、离线加载、新鲜Windows提交内存≥12GiB、5秒监督、截止时间和清理检查。四轮worker/controller COMPLETE，退出后无其他Python worker。额外观察到的提交余量最小值见MORNING_EVIDENCE.json，均远高于2GiB运行停止线；没有OOM/CUDA/NaN/未知遥测停止。实测卡RTX4060 Ti 8188MiB，区别于最初口述RTX4060。加载后reset的allocated/reserved峰值不能代表加载瞬态。

四个探针含CPU模拟、完整REAL请求/生成ID/选中token logprob/strict packet/gold metric/根forward/token账本/资源/监督/收尾，均有可校验完整ZIP。模型缓存与旧adapter留本地，不上传。全部源码pin与ZIP SHA、总账hash链、token守恒重新核对。原主16及旧四轮数据不覆盖。GitHub最后提交与远端SHA核对另见SYNC_RECEIPT.json；报告正文不自引用提交哈希。

历史真实反向缩放诊断仍约3.97%（另一一致权重路径约6.04%）失配，未修复；本轮没有将其默认为已过。selected-token日志不含完整词表分布，不能计算完整熵或策略概率期望。没有训练更新，亦没有本轮梯度/AdamW轨迹可分析。适应性连续诊断同4题、单seed、greedy，以及简单格式示例都限制外推；不做显著性、官方test或预训练去污染声明。

## 判断与下一步（未执行，待审核）

**GO**：有限样本操作ID接口实现、真实数值接口的两条格式fewshot可作为后续诊断候选。**MODIFY**：任务执行/信用估计/训练方案；先区分任务目标理解与固定接口副作用，并解决实际反向路径数值问题。**STOP**：本授权下进一步模型工作、正式Harness学习矩阵与失败长训练恢复。

最小下一步先CPU，不加载模型：封存现有失败反向和标量权重、reduction、dtype、loss scaling路径，写统一的向量加权VJP对照与日志契约；≤120秒/512MiB、0模型/0前向/0反向GPU/0更新，最多3保留版本。记录每项loss、实际上游weight、sum/mean因子、梯度norm/cosine/分量误差及参数顺序。CPU fp64合成等价式门槛相对L2≤1e−8、有限值及正确reduction；失败停止，禁止把CPU通过解释成真实NF4反向修复。CPU准备完成再单独提交真实零更新诊断预算，不能直接训练。

另一个独立最小任务诊断仅为待审核候选：同模型seed42，4个旧题×2条件=8请求、64新token/次、最多512输出token、1次加载、15分钟、零更新。比较当前EMPTY固定review接口与仅明确复述“所求量”、保留其余数值规则/示例的接口，处理文本不得出现gold；预先保存每条prompt/diff及同一严格整段解析。共同基线不复现、计费/资源/数值/持久化失败即停不重试。只判断目标复述是否改变错误数量，并完整报告3个原正确题是否回归；不改变旧4/4 gate，也不因新诊断改善就进入学习。用户可选择优先CPU数值路径而不执行此模型候选。

正式学习预算草案仅供审核：先需实际NF4数值对照门槛、独立新题效用、query信息防火墙及唯一计费实现通过。随后3seed×4臂（Outcome、Full、Sparse、冻结Best-of-N），每臂总上限256个Executor请求，合计3072；每臂30分钟、整轮6小时、同现有1.7B，无付费API。每臂最多96个Proposer请求、最多32次更新（冻结搜索0），全轮≤1152个Proposer请求、≤288更新；Executor每请求最多512新token、Proposer64，合计输出≤1,646,592；每请求输入≤2048，总输入≤8,650,752；工件≤2GiB，12GiB准入/2GiB运行停止线沿用。费用含support选择与query评估，先预留query，不把评价预算全部花到更新；每臂256中64专用于query，192用于support/搜索/学习，父评价也计在192内。按实际请求/token/时间先到限停止，不保证完成全部更新。

该草案先seed42四臂审核再决定43/44，失败停止整轮不重试；固定Executor、优化器/状态采样、支持信息、编辑空间、严格解析及测试集合，query不用于提议/选超参。以同总Executor费用下未见query收益及错误过度自信为主要终点，报告费用曲线、有效非BASE率、全部无效提议、实际更新次数与计时；选中token日志不足以作完整熵时必须明确缺失。真正任务族迁移需另行预注册划分和预算，此3072请求草案本身不保证ACL级迁移证据。当前所有前置gate未满足，**不启动此草案**。
'''
    (N/'MORNING_REPORT.md').open('x',encoding='utf-8').write(text)
    with ledger.lock():
        s=ledger.checked_state();s['status']='REPORT_COMPLETE_MODEL_WORK_STOPPED';s['morning_report_complete']=True
        s['CPU_repair_rounds_by_problem']['probe4_draft_anchor']=2;s['next_question']='WAIT_USER_REVIEW_NO_MODEL_WORK'
        ledger.mutate(s,{'event':'MORNING_REPORT_COMPLETE','report_sha256':sha(N/'MORNING_REPORT.md'),'updates':0,'further_model_work':'STOP_FOUR_PROBES_EXHAUSTED'})
    with (N/'WORK_LOG.md').open('a',encoding='utf-8') as f:f.write('\n## 最终结算及晨报\n\n四个额外探针全部执行COMPLETE但联合gate全FAIL；32请求、473新token、443.676287651062秒、0更新。probe4 A失败按规定不运行B。CPU v1失败与v2修复保留，四轮完整ZIP通过SHA审计。MORNING_REPORT.md已完成；模型工作停止，接下来仅暂停既有automation及同步。\n')
    print({'status':evidence['status'],'extra':sums,'model_seconds':wall,'combined_seconds':total_wall,'journal_records':len(lines)},flush=True)
if __name__=='__main__':main()
