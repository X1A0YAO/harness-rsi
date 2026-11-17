"""No network/model calls: verify failed run conservation and publish honest partial results."""
import ast,json,statistics
from collections import Counter
from fm_common import B,ROOT,read,save,sha
from summarize import records,comparison
from seal_cpu import verify_seal
def main():
    verify_seal();out=B/'real_execution';run=read(out/'RUN_STATUS.json');q=read(out/'QWEN_FINISH.json');rows=records(out/'PIPELINES.jsonl');gr=records(B/'glm_execution/RESPONSES.jsonl');transport=records(B/'glm_execution/TRANSPORT.jsonl');events=records(out/'EVENTS.jsonl')
    assert run['status']=='FAILED_STOP' and run['updates']==0 and not list(out.glob('TRAIN_GROUP_*.json'))
    assert run['cleanup']['qwen']['cleanup_confirmed'] and run['cleanup']['glm']['cleanup_confirmed']
    assert records(B/'glm_execution/EVENTS.jsonl')[-1]['cleanup_confirmed']
    assert q['attempts']['model_loads']==q['attempts']['model_load_attempts']==1 and q['attempts']['optimizer_step_attempts']==0
    assert q['counters']['updates']==0 and q['counters']['parameter_backwards']==3
    assert q['checks']['base_tensor_and_quant_state_sha256_before']==q['checks']['base_tensor_and_quant_state_sha256_after']
    assert q['counters']['Executor_requests']==212 and len(gr)==len(transport)==215
    errors=[r for r in gr if r['result']['status']=='failed'];assert len(errors)==7 and all('ECONNRESET' in r['result']['error'] for r in errors)
    assert len(rows)==210 and sum(r['phase']=='round1' for r in rows)==178
    query=[r for r in rows if r['phase']=='round1'];ids={r['task_id'] for r in query};common=sorted(k for k in ids if len({(r['executor'],r['label']) for r in query if r['task_id']==k})==4);assert len(common)==44
    byexe={ex:comparison([r for r in query if r['executor']==ex],'P0','BASE') for ex in ('qwen','glm')}
    commonstats={ex:{label:sum(r['correct'] for r in query if r['executor']==ex and r['label']==label and r['task_id'] in common) for label in ('BASE','P0')} for ex in ('qwen','glm')}
    costs=read(B/'final_summary/COST_AUDIT.json');totals={ex:{name:sum(v[name] for k,v in costs['per_condition'].items() if "'"+ex+"'" in k) for name in ('input_tokens','output_tokens','stage_attempts','attempts_without_token_usage')} for ex in ('qwen','glm')}
    host=[r['headroom_GiB'] for r in events if r['type']=='HOST_SAMPLE'];nodeends=records(B/'glm_execution/EVENTS.jsonl');lastreq=[r for r in events if r['type']=='GLM_ATTEMPT'][-1]
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    result={'status':'PASS_FAILED_RUN_POSTFLIGHT','experiment_status':'FAILED_STOP_NETWORK','complete_common_query_tasks':44,'Qwen_pair_N':45,'GLM_pair_N':44,'common44_correct':commonstats,'pair_comparisons':byexe,'successful_pipelines':210,'attempted_pipelines':211,'completed_query_pipelines':178,'planned_query_pipelines_round1':256,'actual_Qwen_requests':212,'actual_GLM_attempts':215,'failed_GLM_attempts':7,'network_retries':6,'last_failed_request':{k:lastreq[k] for k in ('task_id','pipeline','stage','attempt')},'token_totals':totals,'GLM_known_total_tokens':run['GLM_observed_usage_tokens'],'GLM_failed_usage_unknown':7,'model_loads':1,'task_parameter_backwards':0,'artificial_gate_backwards':3,'actual_updates':0,'round2_started':False,'all_owned_processes_exit_confirmed':True,'minimum_observed_Windows_commit_headroom_GiB':min(host),'strict_parser_unchanged':True,'sealed43_sources_unchanged':True,'source_sha256':sha(B/'postflight.py'),'additional_model_or_API_calls':0}
    save(B/'POSTFLIGHT.json',result)
    lines=['# 64题双Executor实验：网络失败停止报告','',
    '**STOP（本次执行）；MODIFY（研究方案下一步）。64题第一轮未完成，未训练、未进行第二轮。** 第45道query `gsm8k/train/04530` 的GLM BASE draft在原始尝试及30/60秒退避后的两次重试均发生ECONNRESET。达到每请求最多2次重试上限后按预注册规则结束整轮；不是整轮10次重试额度耗尽。本次没有继续重试、加载第二个模型或改变服务配置。','',
    '## 实际范围与缺失','',
    '64题及支持/训练题在新模型结果前封存；官方test未用。独立抽样seed20261117，扫描12412份历史记录、保守排除旧题；112题分为query64/support32/train16，互不重叠。P0明确为旧v6六次真实更新后的Qwen3-1.7B LoRA终点（参数SHA a27c6605d81a1c08de5df2e572a53e3cd6beba0d9a46cc2dd1b11458777ad614），不是原始base或旧initial。','',
    '32条support pipeline全部完成，各Executor用各自独立反馈。112次Proposer teacher forward含16次人工gate和96次正式P0菜单评分；16个Executor×episode情境实际argmax均为动作1（仅draft QUANTITIES），置信度不同。所有选择在query前封存，不是硬编码重放旧选择，但也没有展示离散动作随情境改变。','',
    '第一轮尝试179/256条评价pipeline，完成178条。44道题完成两个Executor×BASE/P0四组；第45题仅本地两组完成，GLM draft未完成。缺失不填0，不把前缀成绩称作完整64题成绩。停止是网络事件，不能据截尾数据推断全部64题或总体收益。','',
    '|Executor|BASE正确/完成|P0正确/完成|严格格式|每条件缺失/64|','|---|---:|---:|---:|---:|',
    '|Qwen3-1.7B|29/45|26/45|两组均45/45|19|','|GLM-5.3|44/44|44/44|两组均44/44|20|','',
    '|四组共同44题|BASE正确|P0正确|','|---|---:|---:|']
    for ex,v in commonstats.items():lines.append(f'|{ex}|{v["BASE"]}/44|{v["P0"]}/44|')
    lines+=['','|Executor内配对|N|rescue|regression|净差|','|---|---:|---:|---:|---:|']
    for ex,v in byexe.items():lines.append(f'|P0−BASE，{ex}|{v["complete_pairs"]}|{v["rescue"]}|{v["regression"]}|{v["mean_paired_difference"]:+.1%}|')
    lines+=['','以上仅为部分记录的描述性统计。Qwen BASE 29/45的名义95% Wilson区间为49.8%–76.8%，P0 26/45为43.3%–71.0%；GLM 44/44为92.0%–100%。共享8个支持情境且发生截尾，不能将这些区间当作完整64题确认性推断。未达到64个完整配对，预定episode-bootstrap区间标为缺失；不事后更换统计单位制造显著性。逐题rescue/regression和全部缺失见final_summary/ANALYSIS.json。','',
    '## 学习是否执行、能否得出RL结论','',
    'CPU 134项检查通过，K4五动作全部625种采样组合的估计梯度对解析精确收益梯度最大误差1.5266e−16；实际Torch/PEFT角色切换和新GLM合同CPU集成通过。真实NF4人工数值gate通过，relL2=0、cos≈1，三次测试反向未改变权重或Adam状态。','',
    '**真实任务训练组0、任务反向0、optimizer.step 0，P1未产生，第二轮未启动。** 三次反向都是人工数值gate，不能当作RLOO学到有效任务梯度。非零Advantage比例未定义，不能填0或借旧实验比例。第一轮没有完成，所以不能按批准的流程进入训练；也不能用部分query错题临时改变reward/步数或训练候选。','',
    '本地部分结果中，既有P0修改未优于BASE；GLM已完成部分两组均满分，未观测可区分收益。两者都不是本轮权重更新效果。当前无法回答RLOO是否优于P0、学习效率是否提高、能否迁移或Two-step是否有益；没有进行GRPO新训练分支。','',
    '## 全开销与清理','',
    f'累计实际Executor请求427次：Qwen212次成功，GLM215次尝试（208次完成、7次连接重置），其中网络重试6次。成功完整pipeline210条（support32＋query178），另有1条GLM draft失败pipeline。运行耗时{run["seconds"]:.2f}秒，约58.5分钟；未扩大到未授权多seed、更多题或更多训练步。','',
    f'GLM已知usage总69789 tokens：输入{totals["glm"]["input_tokens"]}、输出{totals["glm"]["output_tokens"]}；7次失败usage未知，不填0费用，服务cost=null，无法报告货币价格。Qwen完成Executor stage输入{totals["qwen"]["input_tokens"]}、生成14789 tokens；根forward14901、根输入108228（含Proposer评分），不是精确FLOPs。分条件开销见final_summary/PER_CONDITION_COST.csv。','',
    f'模型加载1次，优化器构造1次但step尝试0；最低观测Windows提交余量{min(host):.2f}GiB。加载前显存准入通过，未发生OOM。Qwen原始base tensor及quant状态终点hash与起点一致，全部Executor调用adapter禁用。GPU观测峰值allocated约{q["resource"]["GPU_peak_allocated"]/1024**3:.2f}GiB，从加载后reset起算，不能冒充加载瞬时或全桌面进程峰值。','',
    '两个专属RPC进程正常退出且确认清理；GLM内部bridge子进程退出也单独确认。未终止普通研究会话或用户应用。runner捕获失败后完成清理，外层进程exit code为0；**实验是否成功以RUN_STATUS.json的FAILED_STOP为准**，不能把清理正常退出误判为实验成功。后续调度若依赖退出码，应在新版本CPU检查中修正，当前失败代码不改写。','',
    '## 接口、网络与研究判断','',
    '208次完成GLM响应均走新final-message合同，reasoning单列，原严格数字解析未改；本轮已完成query review均格式合法。失败均为ECONNRESET、没有可评分的完整响应，不是答错/格式失败后重采。客户端记录不足以定位网关、TLS或服务器根因，不推测故障源。原始每次尝试/间隔/HTTP或安全错误码全部保留。','',
    'Qwen为固定NF4 base、greedy512/64；GLM仍有reviewer system、文本角色、4096输出cap与不可控seed。两者不是等token/时间预算的模型比较，不能将原始分差归因于Proposer迁移。当前最先要解决的工程阻碍是GLM长批次连接稳定性；研究上仍须验证候选修改的独立收益与可学习奖励。','',
    '**本次停止后不自动恢复。** 后续若恢复，应保留全部已完成条目、原64题、support反馈、P0选择及固定训练规则，从未完成pipeline开始，不能重新抽题、重跑到答对或让64题逐题答案进入优化。恢复需要新的GPU加载额度和明确的失败请求预算；应先准备并CPU验证可恢复的worker/调度，而非直接重跑整批。官方test仍保留。','',
    '## 交付与限制','',
    'PLAN.md、IMPLEMENTATION.json、AUTHORIZATION.json、assets_v3保存配置/题目/角色隔离/预算；publication_prep保存已发布准备材料的校验回执。三版CPU数据准备的失败和修复、活跃RUN.log发布清单修正均保留，不涉及任何额外模型/API调用。原实验目录、权重和报告未覆盖。','',
    '完整新执行记录由publication_final/EXECUTION_EVIDENCE.tar.gz归档发布；原始qwen_execution、glm_execution、real_execution保留本地。initial_adapter.pt及三份人工gate梯度.pt完整保留本地，SHA/路径见publication_final/CHECKPOINT_MANIFEST.json；大二进制未上传，不声称GitHub包含全部权重。本轮没有训练后权重可提交。','',
    '以ACL研究标准，当前是数学/数值和接口准入通过、长批次受网络中断的探索记录，不能写作已完成64题学习实验，更不能宣称RL有效。下一步应先稳定执行与可恢复性，再按原隔离协议完成评价和独立训练，而不是依据截尾负/正差调参。','']
    with (B/'EXPERIMENT_RLOO_REPORT.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    print(json.dumps({k:result[k] for k in ('experiment_status','common44_correct','actual_Qwen_requests','actual_GLM_attempts','failed_GLM_attempts','actual_updates','all_owned_processes_exit_confirmed')}))
if __name__=='__main__':main()
