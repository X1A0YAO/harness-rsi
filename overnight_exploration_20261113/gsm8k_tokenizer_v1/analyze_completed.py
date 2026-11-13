"""Saved-only tokenizer audit. Never imports tokenizer or orchestration modules."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent
assert not (B/'AUDIT.json').exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((B/'RESULTS.json').read_text());prepared=json.loads((B/'PREPARED.json').read_text())
assert (B/'exit_code').read_text().strip()=='0'
for x in prepared['files']:assert sha(B/x['file'])==x['sha256']==r['source_sha256'][x['file']]
tasks=[json.loads(x) for x in (B/'task_progress.jsonl').read_text().splitlines()]
feedback=[json.loads(x) for x in (B/'feedback_progress.jsonl').read_text().splitlines()]
assert len(tasks)==len({x['id'] for x in tasks})==r['candidate_tasks']==176
assert len(feedback)==r['actor_input_checks']==14
assert r['fixture_executor_inputs']==12*176 and r['restoration_checks']==2*176
allocation_path=B.parent/'gsm8k_candidate_v1/CANDIDATE_SPLITS.json'
assert sha(allocation_path)==r['split_sha256']
allocation=json.loads(allocation_path.read_text())
expected={(split,key) for split,groups in allocation['splits'].items() for group in groups for key in group['ids']}
assert expected=={(x['split'],x['id']) for x in tasks}
assert max(max(x['executor_upper_bounds'].values()) for x in tasks)==r['max_executor_bound']==764
overflow=sorted({x['fixture'] for x in feedback if x['rejected_before_generation']})
replaced=sorted({x['fixture'] for x in feedback if x['feedback_contains_replacement_char']})
assert overflow==r['feedback_overflow_fixtures']==['newlines','tabs']
assert replaced==r['feedback_replacement_fixtures']==[]
unavailable=sorted({x['fixture'] for x in feedback if (x['choice'] or {}).get('unavailable')})
assert unavailable==['multibyte_prefix']
for row in feedback:assert row['rejected_before_generation']==(row['actual_actor_input_tokens']>2048)
assert len(set(r['future_suppressed_IDs']))==r['padding_IDs_absent_from_tokenizer']+r['added_control_IDs']-1==292
assert r['embedding_vocabulary_size']-r['tokenizer_vocabulary_IDs']==267
assert r['eos_id'] not in r['future_suppressed_IDs']
assert r['counts']=={'tokenizer_loads':1,'model_loads':0,'forwards':0,'backwards':0,'GPU_calls':0,'updates':0,'scoring_calls':0,'paid_API_calls':0}
summary=[]
for label in dict.fromkeys(x['fixture'] for x in feedback):
    group=[x for x in feedback if x['fixture']==label]
    assert len(group)==2 and len({x['shared_sha256'] for x in group})==1
    summary.append({'fixture':label,'min_actor_input':min(x['actual_actor_input_tokens'] for x in group),
     'max_actor_input':max(x['actual_actor_input_tokens'] for x in group),
     'rejected':any(x['rejected_before_generation'] for x in group),'unavailable':label in unavailable,
     'choice':group[0]['choice']})
audit={'status':'COMPLETE_SAVED_AUDIT_FEEDBACK_REQUIRES_MODIFY','source_unchanged':True,
 'all_candidate_ids_unchanged':True,'task_rows':176,'actor_fixture_rows':14,
 'active_feedback_fixtures':6,'unavailable_controls':unavailable,'feedback_summary':summary,
 'max_executor_bound':764,'overflow_fixture_types':overflow,'scoring_tokenizer_model_reloads':0,
 'source_sha256':sha(Path(__file__)),'input_sha256':{n:sha(B/n) for n in ('RESULTS.json','PREPARED.json','task_progress.jsonl','feedback_progress.jsonl','cpu.log','exit_code')}}
with (B/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
table=['| 父反馈夹具 | 两个槽位完整输入token（min–max） | 结果 |', '| --- | ---: | --- |']
for x in summary:
    status='UTF8控制未覆盖；空占位' if x['unavailable'] else ('调用前超长拒绝' if x['rejected'] else '固定夹具内可容纳')
    table.append(f"| {x['fixture']} | {x['min_actor_input']}–{x['max_actor_input']} | {status} |")
report=f'''# GSM8K实际Qwen输入检查：反馈长度合同需要修改

**Executor输入包络通过；父反馈序列化暴露超长，整体建议MODIFY。**
一次CPU tokenizer加载完成，28.11秒，峰值RSS约{r['peak_RSS_KiB']/1024:.2f}MiB，
exit0。没有模型权重加载、GPU、前向/反向、评分或参数更新；没有重跑旧实验。
预设超长拒绝是诊断结果，不能把进程exit0当成整套GPU预检已经就绪。

## 实际任务输入

用冻结GSM8K模板与真实Qwen tokenizer检查全部176候选ID，2112固定输入和352项
父槽位恢复比较。64-token槽位/512-token第一稿的分段ID输入最大包络764，均小于
2048。原题在此子集NFC规范化前后均未变化，渲染保留问题与共同答案合同。
draft不依赖review槽位；没有按长度/分数换题或删掉难例。

所有2112夹具输入的IDs与canonical全文重分词不同，即使可解码为相同文本。
这是本分段输入表示的区别，不是已测模型误差/质量下降或行为等价；实际能力
仍须未来同表示固定Executor测试。原IFEval输入合同不是本次GSM8K证据的替代。

## 48原始token不保证最终上下文48token

冻结编排先截父最终输出前48个token、解码，再把四条反馈放入JSON，最后整段
Proposer上下文重新分词。JSON转义/边界重分词会改变成本。预设最长单token连续
换行和tab均为16字符；48个这样的token是768字符，在四条反馈中经转义后，完整
actor输入变成3503tokens。两个槽位均触发原有2048检查并拒绝；没有缩短后补测。

{chr(10).join(table)}

![固定父反馈的实际tokenizer输入](feedback_lengths.png)

7个列名中只有6个有效反馈类型；预先指定🙂/汉/€在本tokenizer中均为单token，
所以无法按该规则构造多token字符截断负控。`multibyte_prefix`两行只是明确标为
unavailable的空占位，不当作Unicode截断安全性通过。没有观察到U+FFFD不证明
任意生成序列都可安全截断；不在本轮增加另一个字符来追求预想结果。

这些是人工极端输入，不是Qwen实际输出；不能用2/6或4/14估计运行失败概率。
目前没有真实父轨迹说明该边界在greedy输出中的发生率。长度保护确实阻止超预算
调用，但未来合法父反馈仍可能使能力预检中止，因此不应直接宣布runner就绪。

## 本地词表与未执行的解码合同

tokenizer包含151669个ID，模型config的embedding词表为151936，差267个填充ID。
本地新增控制token共26个，包含未被标为special的think/tool等标记。新增HFCodec
为此候选策略显式列出292个屏蔽ID（267padding+25非EOS控制）；EOS151645保留。
这只是未来后端的policy/身份定义，**未运行logits屏蔽、采样或概率归一化验证**。
没有改动历史实验的解码、reward或参数。后端还需证明遵守同一mask与序列score。

codec绑定三份tokenizer/config资产hash；前后相同。transformers/tokenizers/jinja2
版本为{r['versions']['transformers']}/{r['versions']['tokenizers']}/{r['versions']['jinja2']}。
USE_TORCH/TF/FLAX=0，执行末框架模块未加载；Python open/socket保护不等于OS沙箱。
完整长度、原始fixture IDs、实际反馈前缀、拒绝与hash见两个progress日志。

## 后续最小修正方向（尚未执行）

保留本次v1结果和所有源码。优先把父反馈改为显式有预算的token片段输入，避免
JSON转义后再分词的隐含膨胀；或者在采样新槽位之前，按实际完整输入计数确定性
缩短父反馈，冻结规则并保留截断计数。不用联合拒绝新槽位重采样来修长度问题。
父反馈在新子提议之前已固定，统一的预处理无需依赖任一个新采样组件，因此
可以保留条件独立的设计；这不证明实际RNG或训练score实现已正确。

下一版须另存版本/目的/预算，专门复查本次换行/tab证据与预先定义的真实字节
截断控制，不能覆盖本轮或以“重测直到过”为成功定义。当前**不继续原方案加载
模型、不训练、不开始大规模或真实Harness评测**。修正输入后仍缺真实backend、
host准入/全局watchdog、RNG/KV与mask-normalized概率验证、任务收益和迁移结果。

**GO：本次离线诊断证据。MODIFY：父反馈长度/字符合同。STOP：今夜GPU与旧失败恢复。**

[冻结计划](PLAN.md)、[HFCodec](codec.py)、[逐任务](task_progress.jsonl)、
[全部反馈夹具](feedback_progress.jsonl)、[完整结果](RESULTS.json)、
[只读核对](AUDIT.json)、[原始日志](cpu.log)。独立审计只读保存结果，未再次加载
tokenizer或增加模型/评分调用。长期ACL目标仍在进行，不能用这个准备结果替代。
'''
with (B/'REPORT.md').open('x') as f:f.write(report)
print(json.dumps({'status':audit['status'],'active_feedback_types':6,'unavailable':unavailable,'overflow':overflow,'max_executor_bound':764}))
