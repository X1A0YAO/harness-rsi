import hashlib,json,ast,os
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):
    with (B/n).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,ensure_ascii=False)
def main():
    a=read(B/'RESULTS.json');run=read(B/'RUN_STATUS.json');live=read(B/'LIVE_INTERFACE_AUDIT.json');cpu=read(B/'CPU_RESULTS.json');score=read(B/'CPU_SCORE_RESULTS.json')
    assert a['interface_acceptance'] and live['status']=='PASS' and cpu['status']==score['status']=='PASS'
    assert run['bridge_unchanged'] and run['cleanup_confirmed'] and run['calls']==16 and run['seconds']<=905
    assert all(a['conditions'][h]['completed_reviews']==4 for h in a['conditions'])
    history={}
    for folder in ('glm_executor_probe_20261117_v3','glm_response_contract_20261117_v1'):
        manifest=read(B.parent/folder/'PUBLICATION_MANIFEST.json')
        for f in manifest['files']:
            assert sha(ROOT/f['path'])==f['sha256'],f['path'];history[f['path']]=f['sha256']
    assert read(B.parent/'glm_executor_probe_20261117_v3/RESULTS.json')['conditions']['BASE_BASE']['correct']==3
    for f in B.glob('*.py'):ast.parse(f.read_text(),filename=str(f))
    traces=[json.loads(x) for x in (B/'TRANSPORT.jsonl').read_text().splitlines()]
    reasoning_tokens=sum((t['usage'].get('output_tokens_details') or {}).get('reasoning_tokens',0) or 0 for t in traces)
    receipts={'status':'PASS','historical_published_files_unchanged':len(history),'historical_primary_scores_unchanged':True,'live_API_calls':16,'completed_pipelines':8,'contract_passes':16,'strict_valid_reviews':sum(x['strict_valid'] for x in a['conditions'].values()),'local_model_loads':0,'updates':0,'retries':0,'CPU_API_calls':0,'cleanup_confirmed':True,'additional_API_calls_in_analysis':0,'source_sha256':{p.name:sha(p) for p in B.iterdir() if p.suffix in ('.mjs','.py')},'historical_hashes':history}
    save('AUDIT.json',receipts)
    text=['# GLM新响应合同：真实验收与固定Harness对照','',
    '**真实接口验收GO；训练准入仍为MODIFY。** 新进程1.1.0完成16次真实API请求、8条draft/review pipeline；均满足glm-responses-final-message-v1，TLS有效、HTTP200、服务model=glm-5.3。0次重试、0本地模型加载/反向/更新。此前v1/v2/v3及接口修复结果未覆盖。','',
    '## 本轮协议与预算','',
    '承接用户“现在继续实验吧”，只运行PLAN.md提前限定的最小真实验收。沿用既有实验室GLM授权和配置，不读出、输出或硬编码key，不改TLS/代理/模型。使用原4道已见开发题和固定QUANTITIES+BASE选择，不新采样或训练Proposer。BASE+BASE为基线；只改变draft instruction一个组件。','',
    '16份渲染提示与旧版在相同draft输入下逐字匹配；真实review只接收新合同的final-only draft。reasoning及顶层output_text保存在响应审计中，不能进入数值解析或下游会话。CPU重放全部16份实际raw_response再次得到相同answer。严格数字解析器未改，不从说明文提取数字；gold仅本地评分，不发给API。','',
    f'本轮16/16请求，8/8任务pipeline，正式耗时{a["seconds"]:.3f}秒，上限900秒＋5秒收尾；自建子进程退出已确认，未重启其他MCP会话。usage输入{a["usage"]["input_tokens"]}、输出{a["usage"]["output_tokens"]}、总计{a["usage"]["total_tokens"]} tokens；其中服务记录reasoning tokens={reasoning_tokens}，包含在输出中。所有16次usage完整；cost均null，无法报告货币费用。每请求4096输出上限保持不变，未为错答案重试。','',
    '## runnable、格式与任务正确性分别统计','',
    'runnable/响应合同：16/16完成；最终review严格格式合法：8/8。下表正确率使用原gold，不能因完成执行而计为成功。','',
    '|Harness|严格格式|任务正确|成功率|描述性95% Wilson区间|','|---|---:|---:|---:|---:|']
    for h,v in a['conditions'].items():
        lo,hi=v['Wilson_95_interval_descriptive'];text.append(f'|{h}|{v["strict_valid"]}/4|{v["correct"]}/4|{v["success_rate"]:.0%}|{lo:.1%}–{hi:.1%}|')
    text+=['','|题目|BASE最终消息|QUANTITIES最终消息|rescue|regression|','|---|---|---|---:|---:|']
    for p in a['paired']:text.append(f'|{p["task_id"]}|{p["BASE_final"]}|{p["QUANTITIES_final"]}|{p["rescue"]}|{p["regression"]}|')
    text+=['',f'配对n={a["paired_tasks"]}，rescue={a["rescues"]}、regression={a["regressions"]}、净差={a["paired_net_change"]:+.0%}。两侧exact McNemar p={a["exact_McNemar_p_descriptive"]:g}。区间和p值仅作小样本描述：这些是反复使用的固定开发题，非随机抽样总体，不能据此宣称显著、可重复或泛化收益。没有独立重复，因此无法估计每题每Harness的Executor方差，也不能给出相对噪声的可靠效应。','',
    '01438的BASE draft把制作当天算作day1，得到day4=10；review返回纯数值10。题目问制作后第四天，保留原gold=5，故记错。QUANTITIES返回5并记对。这次是最终答案内容的真实差异，非reasoning污染、解析放宽或网络缺失；不因存在语义解读差异更换gold或剔除任务。','',
    '## 与旧结果的关系','',
    '旧v3原主评分BASE3/4、QUANTITIES4/4保持不变；旧差异在01330，来源是reasoning与final拼接。旧保存响应的final-only离线诊断两组4/4，是另一分析口径，不能覆盖历史主分或作为本轮独立重复。','',
    '本轮同样3/4对4/4，但错误转移到01438，不能用相同汇总数宣称复现同一个rescue。本轮01330两组均45。旧v3的01438 BASE final为5，而新批次为10：说明不同运行可出现差异，但新合同也改变了传给review的draft内容，故不能把跨协议差异全部归因于服务随机性。应在同一新协议下做预定重复。','',
    '## 能否开始RLOO','',
    '尚不能。本轮只有两个固定Harness的接口验收，没有on-policy候选组、Reward/Advantage/Log-probability训练日志或梯度更新。RLOO有效梯度、非零Advantage比例、RLOO优于未训练Proposer、GRPO同预算对比均为未测，不能将一个rescue虚构成RL训练信号。本轮没有新Proposer生成，无法证明模型学会利用GLM反馈。','',
    'No-op/Random Valid Patch/Untrained Proposer的完整可学习性pilot仍未完成。没有第二次Harness修改：draft→review是Executor两阶段，不是Two-step Harness Intervention；本轮无法判断局部最优或两步额外收益。','',
    '协议限制仍包括研究评审system、角色文本化、4096输出cap、不可控解码seed/temperature及模型alias版本；不能与旧Qwen原512/64 greedy做严格同成本能力比较。BASE始终先执行、固定小题集和无重复也限制因果解释。','',
    '## 后续最小工作与复现','',
    '优先补同协议重复性诊断，见NEXT_PILOT.md：建议4题×2固定Harness×3次完整重复=24条pipeline、48次API、15分钟、0训练，预定平衡顺序；这是待独立分配预算，未启动。即使观察到稳定案例，也仅允许规划完整奖励可学习性pilot，不能直接宣称ACL级方法贡献或扩大训练。','',
    'CPU检查：node test_cpu.mjs；WSL .venv-round1/bin/python analyze.py --cpu。真实执行：node run.mjs；评分：WSL Python analyze.py；审计：node audit_live.mjs 与 WSL Python finalize.py。文件排他创建：复跑必须复制源码到同层新目录，不得复用已含RUN_PLAN/结果的目录。已有bridge、CA和授权实验室额度为真实请求前提。','',
    f'本轮CPU集成：16份旧提示逐字比较、4个真实依赖假transport端到端场景（成功/截断/网络错误/格式错误）、严格评分与缺失数据测试通过，0真实CPU API调用；真实16份raw-response及prompt重建审计通过。{len(history)}个历史已发布文件哈希保持不变。所有请求、逐候选固定修改、两阶段结果、单独推理、usage及完整响应位于EVENTS.jsonl、RESPONSES.jsonl、TRANSPORT.jsonl；汇总见RESULTS.json。','',
    '**结论：接口已可用；现有数据不足以证明Harness稳定改善，更不足以证明RLOO有效。最值得解决的是同协议下修改收益相对执行波动的可辨识性。到达16次预算后停止，无追加请求或训练。**','']
    with (B/'EXPERIMENT_RLOO_REPORT.md').open('x',encoding='utf8') as f:f.write('\n'.join(text))
    print('PASS historical hashes, live-interface and resource audit; standalone experiment report saved;0 added API')
if __name__=='__main__':main()
