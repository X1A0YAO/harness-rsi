"""CPU report and response-field boundary diagnosis; primary score unchanged."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main():
    a=read(B/'RESULTS.json');plan=read(B/'RUN_PLAN.json');trace=[json.loads(x) for x in (B/'transport_trace.jsonl').read_text().splitlines()]
    diagnostic=[]
    for r in a['reviews']:
        request=read(B/(r['task_id'].split('/')[-1]+'_'+r['harness']+'_review_request.json'))
        t=next(x for x in trace if x['index']==request['index'])
        parts=[c.get('text','') for item in t.get('output',[]) if item.get('type')=='message' and item.get('role')=='assistant' for c in item.get('content',[]) if c.get('type')=='output_text']
        diagnostic.append({'task_id':r['task_id'],'harness':r['harness'],'primary_bridge_text':r['review_raw'],'primary_strict':r['strict'],'service_final_message_text':'\n'.join(parts),'reasoning_text_separately_present':any(x.get('type')=='reasoning' for x in t.get('output',[])),'not_used_to_replace_primary_score':True})
    with (B/'OUTPUT_BOUNDARY_DIAGNOSTIC.json').open('x') as f:json.dump(diagnostic,f,indent=2)
    lines=['# GLM Executor固定Harness对照v3','',
      '**本批次完成；研究结论MODIFY。** 三次间隔连接验证通过，随后16次正式请求全部成功，8条完整两阶段pipeline。没有重新加载/推理Qwen Proposer或训练；保留已有QUANTITIES+BASE选择。','',
      '## 主评分（原严格接口，不改解析）','',
      '|Harness|严格合法/4|正确/4|','|---|---:|---:|']
    for h,r in a['conditions'].items():lines.append(f'|{h}|{r["strict"]}|{r["correct"]}|')
    lines+=['','|题|BASE review原文|修改后review原文|BASE正确|修改正确|','|---|---|---|---:|---:|']
    for p in a['paired']:
        x=next(r for r in a['reviews'] if r['task_id']==p['task_id'] and r['harness']=='BASE_BASE');y=next(r for r in a['reviews'] if r['task_id']==p['task_id'] and r['harness']=='QUANTITIES_BASE')
        lines.append(f'|{p["task_id"]}|{x["review_raw"].replace(chr(10),"<br>")}|{y["review_raw"].replace(chr(10),"<br>")}|{p["BASE_correct"]}|{p["QUANTITIES_correct"]}|')
    lines+=['',f'主接口观测救回{a["rescues"]}、回归{a["regressions"]}、净+1/4。仅4道旧开发题、一次随机服务执行，无独立重复/随机性控制；两侧配对exact McNemar p=1（唯一discordant pair）。不构成显著性、泛化或稳定提升证据。','',
      '## 差异来自输出边界，不能归功于修改能力','',
      '01330的BASE review完整桥接文本为“Simple. 45.\\n45”，严格解析拒绝；trace中reasoning单独包含“Simple. 45.”，最终assistant message为“45”。修改后完整文本仅“45”。因此表面的救回混入了桥接把推理段与最终答案拼接的影响。',
      '所有8个服务端最终assistant message分别为对应正确数值45/5/60/1，两个Harness各4/4；这是字段级诊断，不替代主评分、不据此放宽解析、截数字或重跑到答对。未来若正式区分reasoning与final，须先改接口合同并CPU验证，再另立协议。',
      '本4题对GLM最终数值答案可能已接近饱和，但样本太小且已用，不能推断模型能力上限。当前不能认定Proposer改善了GLM Harness，更未验证它利用GLM反馈学习或迁移。','',
      '## 网络与费用','',
      '14:57:34、14:58:06、14:58:38（上海，结束时间）三次default/fresh/default探针分别HTTP200、TLS授权有效、model=glm-5.3，间隔约30秒；全部返回5，共212 tokens。随后正式对照约52.24秒完成，服务返回均glm-5.3，模型别名的底层权重版本未独立验证。',
      f'正式usage：{a["task_usage"]}；含gate总usage={a["all_observed_usage_tokens"]}。output包含服务记录的推理token，不能等同可见答案长度；服务cost字段为null，不能报货币费用。原实验室额度已获用户许可。',
      '总19次实际API请求、0重试，未超过本批次上限。用户后到消息允许网络失败退避重试，本批已完成故未使用；不因格式或错误答案重采样。此前v1/v2失败调用成本单独保留，不能把其请求混成新的独立样本。',
      '本批次短时网络成功，不证明持续恢复。旧v2六连成功后仍reset；恢复发生在桥接补丁前，不能把网络改善归因补丁。旧记录及管理员无密钥故障单见v2目录。','',
      '## 协议限制与停止','',
      '研究评审system提示、4096输出上限、文本化few-shot、缺少原512/64 greedy和seed控制；不能与旧Qwen做严格同成本能力比较。只在同一GLM桥接协议内比较固定两Harness。标准答案未发送给GLM，仅CPU对最终review计分。',
      '4题均是已使用开发题，没有新确认性评价。Qwen3-1.7B保留，已有选择仅回放，初始/终点此前选择相同；无新Proposer生成、GPU加载、反向或更新。无复杂多代理/Router/critic。',
      '**MODIFY：优先处理reasoning/final输出合同，再在有区分度且独立预定的小题集验证。** 不建议凭3/4→4/4扩大训练或宣称RL有效。本轮完成后停止，不追加调用。','']
    with (B/'REPORT.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    with (B/'AUDIT.json').open('x') as f:json.dump({'status':'PASS_CPU_COMPLETED_GLM_PROBE_AUDIT','API_gate_calls':3,'API_task_calls':16,'retries':0,'completed_pipelines':8,'strict_parser_unchanged':True,'primary_scores_not_replaced_by_field_diagnostic':True,'Qwen_loads':0,'Proposer_new_calls':0,'updates':0,'trace_model_all_glm_5_3':True,'source_hashes':a['source_hashes']},f,indent=2)
    print('Saved final report; primary3/4 vs4/4, boundary-diagnostic final messages both4/4; no added calls')
if __name__=='__main__':main()
