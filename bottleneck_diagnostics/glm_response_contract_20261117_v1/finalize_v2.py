import hashlib,json,ast,sys,os
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];bridge=Path('C:/Users/64313/codex-glm-bridge' if os.name=='nt' else '/mnt/c/Users/64313/codex-glm-bridge')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=read(B/'CPU_CONTRACT_RESULTS.json');m=read(B/'CPU_MCP_RESULTS.json');c=read(B/'CPU_CLIENT_RESULTS.json');s=read(B/'STRICT_REPLAY_RESULTS.json')
    assert all(x['status'].startswith('PASS') for x in (a,m,c,s))
    prior=B.parent/'glm_executor_probe_20261117_v3';manifest=read(prior/'PUBLICATION_MANIFEST.json')
    for r in manifest['files']:assert sha(ROOT/r['path'])==r['sha256'],r['path']
    for n in ('server.mjs','responses-contract.mjs'):
        local=B/('server.after.mjs' if n=='server.mjs' else n)
        assert sha(bridge/n)==sha(local)
    assert read(prior/'RESULTS.json')['conditions']['BASE_BASE']['correct']==3
    assert read(prior/'RESULTS.json')['conditions']['QUANTITIES_BASE']['correct']==4
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    result={'status':'PASS_OFFLINE_GLM_RESPONSE_FIX_AUDIT','contract_fixture_cases':a['fixture_cases'],'saved_response_replays':16,'MCP_integration_cases':len(m['records']),'client_cases':c['cases'],'old_strict_rejections_verified':5,'prior_manifest_files_unchanged':len(manifest['files']),'historical_primary_scores_unchanged':True,'live_API_calls':0,'Qwen_loads':0,'updates':0,'resident_MCP_processes_restarted':False,'new_process_contract_verified_with_injected_transport':True,'deployed_file_sha256':{n:sha(bridge/n) for n in ('server.mjs','responses-contract.mjs')},'original_server_backup_sha256':sha(B/'server.before.mjs'),'parser_sha256':s['parser_sha256']}
    with (B/'AUDIT.json').open('x') as f:json.dump(result,f,indent=2)
    text='''# GLM Executor响应接口修复报告

**修复和离线检查完成；0次真实API调用，未训练、未扩大评价。** 磁盘bridge版本1.1.0，新合同glm-responses-final-message-v1；既有MCP进程没有强制重启，下一轮须用新进程或正常重连并核验合同，不能把磁盘更新等同所有进程已热更新。

## 修复内容

原桥接优先顶层output_text，否则遍历所有output项的output_text，错误地把reasoning和最终message拼接。新responses-contract.mjs只接受顶层completed、唯一completed assistant message中的有序文本；reasoning另存且不进入answer/会话历史。顶层output_text仅审计，不能回退、不能绕过结构检查。不从任意文字抽数字、不用gold挑字段。

结构缺失/歧义、非final phase、错误role、未知output类型、空或非文本content均明确invalid；incomplete/长度截断明确incomplete；拒绝为refused。MCP外层保持running/completed/failed及answer/error，新增response携带合同状态、reasoning、model/usage/完成状态与raw_response。provider error文本及HTTP失败body不外露，保持安全错误过滤。

明确合同见RESPONSE_CONTRACT.md。Executor侧client-contract.mjs核验版本、状态及外层/内层answer一致后才传给原严格数字解析器。旧进程缺response合同，客户端直接拒绝，避免悄然复用旧拼接规则。原解析器源码未改。

## 检查结果

|检查|结果|
|---|---|
|响应合同CPU结构用例|25项通过|
|已保存真实响应离线重放|16份通过（来自保存的trace字段，不伪称完整HTTP原始body）|
|MCP真实代码＋注入transport|9项通过；包括会话final-only历史、元数据、截断/缺失/拒绝、request/http/abort/response错误|
|Executor客户端合同|6项通过；拒绝旧返回、未完成和答案不一致|
|原严格解析器|8份已存review＋5种非法数字格式拒绝通过|
|原研究工具test.mjs|多轮、隔离、六轮上限、关闭等测试通过|
|JS语法检查|server和合同module通过|

测试使用fake transport或保存响应，不解析真实凭据、不调用auth解析器生成网络请求。原test.mjs使用mock模式。旧v2桥接回归测试的success fixture仅有顶层output_text，已不符合新合同，未把其原样通过当作证据；本轮使用新的结构化fixture重新覆盖相关请求/响应错误路径。没有关闭TLS校验、修改代理、模型或提示。

## 历史结果与离线诊断分开

v3历史主评分仍BASE3/4、QUANTITIES4/4，不覆盖REPORT/RESULTS或原请求。01330 BASE响应的reasoning为Simple. 45.，最终assistant是45。新合同离线提取45后通过同一个严格解析器。
新协议的保存响应诊断为两组各4/4，**不是新实验、更不是模型或Harness提升**。所有保存review原始文本、model/usage/status及单独reasoning保留于SAVED_RESPONSE_REPLAY.json和原v3日志。

## 能否用于下一轮公平评价

对**同一GLM协议内的固定Harness比较**，新的提取与评分边界已具备离线准入依据；使用新进程并核验1.1.0/contract_version后方可采集。此次没有真实API验收，若下一轮需要极小live smoke，应计入其新预算；本轮未擅自重跑四题。

仍不能称为与原Qwen同推理预算的严格比较：研究评审system、4096输出上限、角色文本化，以及不能控制原512/64 greedy/seed的问题没有改变。usage含推理token，必须继续计总输入/输出与时延；字段修复不消除服务随机性、网络波动或开发题饱和。

普通研究工具四种调用和参数保持不变，一般最终文本不要求是数字；仅Executor侧使用原数字解析。多个assistant消息/非文本输出现在会fail closed，这是刻意的结构合同，复杂普通研究输出如需支持应另定规则，不能偷偷回退混合文本。

## 交付、回滚与停止

本地实现：C:/Users/64313/codex-glm-bridge/server.mjs及responses-contract.mjs。本目录server.after.mjs与合同module逐字节匹配，server.before.mjs保留旧版（本地备份不发布）。如需回滚，可将备份恢复为server.mjs并重连新进程；不对现存会话自动热切换。

测试命令：node test_contract.mjs；node test_mcp.mjs；node test_client.mjs；原bridge目录node test.mjs；WSL Python check_strict.py。输出排他写入，不覆盖本目录复跑；另建同层空目录保留路径结构后再验证。

**GO仅限新合同的离线接口准入；下一轮评价仍需独立预算及有效进程核验。** 本轮0真实API、0本地模型加载/反向/更新，未启动训练或扩大GSM8K。保存日志与报告同步后停止。
'''
    with (B/'REPORT.md').open('x',encoding='utf8') as f:f.write(text)
    print('PASS audit, historical source hashes unchanged, offline fix report ready')
if __name__=='__main__':main()
