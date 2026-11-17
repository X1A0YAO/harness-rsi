"""Preserve partial failures, audit sealed files, and write the research report."""
import ast,hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=read(B/'RESULTS.json');run=read(B/'RUN_STATUS.json');live=read(B/'LIVE_INTERFACE_AUDIT.json');pre=read(B/'PREFLIGHT.json')
    assert live['status']=='PASS_OBSERVED_RECORDS' and run['cleanup_confirmed'] and run['code_unchanged'] and run['bridge_unchanged']
    assert run['calls']<=48 and run['seconds']<=905
    for n,h in pre['source_sha256'].items():assert sha(B/n)==h,n
    assert sha(B/'SCHEDULE.json')==pre['schedule_sha256']==read(B/'RUN_PLAN.json')['schedule_sha256']
    history={}
    for folder in ('glm_executor_probe_20261117_v3','glm_response_contract_20261117_v1','glm_executor_contract_live_20261117_v1'):
        for r in read(B.parent/folder/'PUBLICATION_MANIFEST.json')['files']:
            assert sha(ROOT/r['path'])==r['sha256'],r['path'];history[r['path']]=r['sha256']
    for f in B.glob('*.py'):ast.parse(f.read_text(),filename=str(f))
    audit={'status':'PASS','old_files_verified_unchanged':len(history),'API_calls':a['API_calls'],'updates':0,'local_model_loads':0,'retries':0,'cleanup_confirmed':True,'schedule_and_preflight_sources_unchanged':True,'code_sha256':{p.name:sha(p) for p in B.iterdir() if p.suffix in ('.py','.mjs')},'new_requests_in_analysis':0}
    with (B/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
    complete=a['status']=='COMPLETE' and a['completed_pipelines']==24
    headline='重复实验完成；训练建议MODIFY。' if complete else '重复实验失败停止；不重试、不补采。'
    text=['# 固定Harness的同协议重复性诊断','',f'**{headline}** 本轮只验证既有两种固定Harness的收益与执行波动，不训练模型。运行状态`{a["status"]}`。','',
    '## 预定设计与执行','',
    '用户在已发布NEXT_PILOT.md后授权“验证一下吧”。4道既定GSM8K旧开发题、两种固定Harness、每题每条件3次新会话，最多24条draft/review pipeline、48次API，15分钟＋5秒终止宽限，零重试。12个配对先后顺序提前封存，各6对先BASE/先QUANTITIES；不合并之前批次、不挑题、不换gold、不改严格解析器。','',
    'CPU实际依赖集成验证了完整48请求调度、截断/网络失败即停、格式错误不补采、reasoning隔离、旧提示逐字匹配及重复感知评分。0次真实CPU API调用；运行前历史记录及代码哈希检查通过。','',
    f'本轮实际{a["API_calls"]}次API、{a["completed_pipelines"]}/24条完整pipeline、{a["complete_pairs"]}/12个完整配对，耗时{a["seconds"]:.3f}秒；响应合同通过{live["response_contract_passes"]}份，原始响应离线重放及提示/顺序审计通过。自建子进程退出已确认。没有新增Proposer生成、本地模型加载、反向或参数更新。','',
    f'usage：输入{a["usage"]["input_tokens"]}、输出{a["usage"]["output_tokens"]}、总{a["usage"]["total_tokens"]} tokens；输出包含reasoning {a["reasoning_tokens"]} tokens。记录cached input {a["cached_input_tokens"]} tokens；缺usage的尝试{a["usage_missing_for_attempts"]}次，未知开销不填0。服务cost=null，无法报告货币费用。模型alias为glm-5.3，不代表权重版本已冻结。','',
    '## 完整结果：执行、格式、正确性分开','',
    '|Harness|完整review/计划|严格数字格式|任务正确|观测成功率|','|---|---:|---:|---:|---:|']
    for h,v in a['conditions'].items():
        rate=f'{v["success_rate"]:.1%}' if v['success_rate'] is not None else '缺失'
        text.append(f'|{h}|{v["completed_reviews"]}/12|{v["strict_valid"]}/{v["completed_reviews"]}|{v["correct"]}/{v["completed_reviews"]}|{rate}|')
    text+=['','分母是有完成合同的review；缺失不填错，格式不合法的完成响应按原严格指标计错。12次是4个任务的3次重复，不能当12道独立任务，也不能把24条pipeline都算独立问题。','',
    '|题目|BASE结果序列|QUANTITIES结果序列|BASE成功数|QUANTITIES成功数|BASE样本方差|QUANTITIES样本方差|配对差序列|','|---|---|---|---:|---:|---:|---:|---|']
    def fmt(x):return '缺失' if x is None else f'{x:.4f}'
    for t in a['by_task']:
        b=t['conditions']['BASE_BASE'];q=t['conditions']['QUANTITIES_BASE']
        text.append(f'|{t["task_id"]}|{b["correct_sequence"]}|{q["correct_sequence"]}|{b["correct"]}/{b["completed_reviews"]}|{q["correct"]}/{q["completed_reviews"]}|{fmt(b["sample_variance_ddof1"])}|{fmt(q["sample_variance_ddof1"])}|{t["paired_differences"]}|')
    text+=['','序列按repeat=1/2/3列出，1为严格格式且gold正确。二值样本方差用ddof=1；仅三次中方差为0不等于真实Executor确定无波动。逐题每条件描述性Wilson区间、最终原文与实际repeat索引保存在RESULTS.json，fresh session不能证明服务随机源独立，故不报告将12次当独立任务的显著性。','',
    '|轮次|BASE正确|QUANTITIES正确|rescue|regression|','|---|---:|---:|---:|---:|']
    for r in a['by_repeat']:
        b=r['conditions']['BASE_BASE'];q=r['conditions']['QUANTITIES_BASE'];text.append(f'|{r["repeat"]}|{b["correct"]}/{b["completed_reviews"]}|{q["correct"]}/{q["completed_reviews"]}|{r["rescue"]}|{r["regression"]}|')
    difference=f'{a["pooled_paired_difference_descriptive"]:+.1%}' if a['pooled_paired_difference_descriptive'] is not None else '缺失'
    text+=['',f'完整配对{a["complete_pairs"]}次中rescue={a["rescues"]}、regression={a["regressions"]}，描述性平均净差{difference}。这是固定条件的执行差异，不是on-policy RLOO候选组，也不是已测得非零Advantage比例。','',
    '## 信号相对执行噪声与训练准入','']
    if not complete:
        text+=['未完成预定重复；缺失部分不补采、不推断。本轮停止，不具备训练准入证据。']
    elif a['rescues']==0 and a['regressions']==0:
        if all(v['correct']==12 for v in a['conditions'].values()):text+=['两种Harness所有重复均正确，当前小题集饱和，未观测可学习的相对收益。此前单次rescue未在本轮重现；不能因满分而宣称修改有效。']
        else:text+=['配对未观测任务收益差异；不能证明固定修改优于BASE，也不能证明两者在总体等效。']
    else:
        stable=a['tasks_with_all3_rescues']
        if stable:text.append('同一任务连续三次rescue的案例为'+', '.join(stable)+'；仍仅为旧开发题的探索案例，不能作为正式RL准入或泛化证据。')
        else:text.append('没有任务在三次配对中均被救回。观测差异不是全三次一致的稳定改善，当前不足以证明修改收益明显超过执行波动。')
        if a['regressions']:text.append('本轮同时出现regression，必须与rescue共同评价；不能仅展示被救回的调用。')
    flips=[t['task_id'] for t in a['by_task'] if t['observed_BASE_flip'] or t['observed_QUANTITIES_flip']]
    text.append('同一题同一条件观察到正确性翻转的任务：'+(', '.join(flips) if flips else '未观察到；重复仅3次，不能据此排除噪声')+'。')
    text+=['','所有题均为反复使用的4个开发任务，题目覆盖狭窄，重复数只有3；无法从这里估计总体收益或充分排除Executor噪声。服务seed/temperature不可控、缓存/权重版本没有完整独立性保证；平衡顺序缓解先后偏差但不是共享随机数配对。','',
    '## 下一步结论与尚未验证的问题','',
    '**MODIFY：暂不训练RLOO。** 本轮不通过不断调reward、剔题或重试制造正向结果。下一阶段应先预注册完整的No-op / Random Valid Patch / Untrained Proposer奖励可学习性pilot，并使用未参与方案选择的小型独立题集，预算明确后再执行；本轮不追加请求。如果模型在小题集饱和，应在不观察新题结果的前提下固定下一份题集，而非从已见错例中挑正例。','',
    'RLOO是否有有效梯度、训练非零Advantage比例、优于未训练Proposer或GRPO、单步与两步Harness比较均未测。本轮固定QUANTITIES仅为已有选择回放；draft→review不是连续两次Harness修改。不能把现有结果包装成RL学习、迁移或局部最优证据。以ACL研究标准，本轮价值是完成接口与可归因性检查，尚不足以建立方法有效性贡献。','',
    '## 复现与留痕','',
    '源码和输出均在独立目录，不覆盖任何旧实验。prepare.py从已通过真实验收的原驱动派生新worker并封存SCHEDULE.json；node test_cpu.mjs；WSL .venv-round1/bin/python analyze.py --cpu；node各mjs语法检查；WSL Python preflight.py；node run.mjs；WSL Python analyze.py；node audit_live.mjs；WSL Python finalize.py。排他写入：任何复跑应另建同层目录，不复用已有RUN_PLAN/结果。','',
    f'运行前和收尾均验证{len(history)}个历史发布文件未变，封存的源文件和schedule哈希未变。EVENTS.jsonl记录每条请求/顺序/停止事件，RESPONSES.jsonl记录完整响应、final-only答案和分离reasoning，TRANSPORT.jsonl记录TLS/HTTP/usage时延。RESULTS.json保留全部review、逐题/逐轮结果、样本方差与区间；CPU_*为无API集成证据。新报告、配置和日志同步GitHub后停止。','']
    with (B/'EXPERIMENT_RLOO_REPORT.md').open('x',encoding='utf8') as f:f.write('\n'.join(text))
    print('PASS sealed schedule, history and run audit; report saved;0 added API')
if __name__=='__main__':main()
