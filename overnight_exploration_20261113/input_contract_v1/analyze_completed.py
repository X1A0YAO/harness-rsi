"""Audit already-saved outputs, without importing tokenizers or model libraries."""
import ast,hashlib,json
from collections import Counter
from pathlib import Path
B=Path(__file__).resolve().parent
assert not (B/'AUDIT.json').exists()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((B/'RESULTS.json').read_text());prepared=json.loads((B/'PREPARED.json').read_text())
assert (B/'exit_code').read_text().strip()=='0'
assert r['status']=='PASS_TOKENIZER_ONLY_CANDIDATE_INPUT_CONTRACT'
for x in prepared['files']:
    assert sha(B/x['file'])==x['sha256']==r['source_sha256'][x['file']]
progress=[json.loads(x) for x in (B/'progress.jsonl').read_text().splitlines()]
assert progress==r['rows'] and len(progress)==176
split_path=B.parent/'ifeval_metadata_v1/CANDIDATE_SPLITS.json'
allocation=json.loads(split_path.read_text());assert sha(split_path)==r['split_sha256']
expected={(split,key) for split,groups in allocation['splits'].items() for group in groups for key in group['keys']}
assert {(x['split'],x['task_key']) for x in progress}==expected
assert r['fixture_executor_inputs']==12*176==2112
assert r['restoration_checks']==2*176==352
assert r['controls_passed']==len(r['controls'])==len(set(r['controls']))==541
assert r['counts']=={'tokenizer_loads':1,'model_loads':0,'GPU_calls':0,'forwards':0,'backwards':0,'updates':0,'verifier_calls':0,'paid_API_calls':0}
assert r['elapsed_seconds']<=120 and r['peak_RSS_KiB']<=2*1024**2
assert r['canonical_full_string_tokenization_differences']<=r['fixture_executor_inputs']
assert max(max(x['executor_upper_bounds'].values()) for x in progress)==r['max_executor_bound']<=2048
assert max(max(x['proposer_input_lengths'].values()) for x in progress)==r['max_proposer_input']<=2048
table=[]
for split in sorted(Counter(x['split'] for x in progress)):
    rows=[x for x in progress if x['split']==split]
    table.append({'split':split,'tasks':len(rows),'max_task_tokens':max(x['task_tokens'] for x in rows),
      'max_draft_bound':max(x['executor_upper_bounds']['draft'] for x in rows),
      'max_review_bound':max(x['executor_upper_bounds']['review'] for x in rows),
      'max_proposer_input':max(max(x['proposer_input_lengths'].values()) for x in rows)})
# The upper bound is additive because fixed pieces and bounded ID segments are concatenated.
source=ast.parse((B/'render.py').read_text())
renderer=next(x for x in source.body if isinstance(x,ast.ClassDef) and x.name=='Renderer')
methods={x.name:x for x in renderer.body if isinstance(x,ast.FunctionDef)}
assert [x.arg for x in methods['proposer'].args.args]==['self','task','target_slot']
assert [x.arg for x in methods['executor'].args.args]==['self','task','stage','slot','draft_ids']
audit={'status':'PASS_SAVED_INPUT_CONTRACT_AUDIT','selected_ids_unchanged':True,
 'frozen_sources_unchanged':True,'progress_rows_match_results':True,'controls':541,
 'fixture_inputs':2112,'restoration_checks':352,'per_split':table,
 'read_only_analysis_no_tokenizer_reload':True,'source_sha256':sha(B/'analyze_completed.py'),
 'input_sha256':{n:sha(B/n) for n in ('RESULTS.json','PREPARED.json','progress.jsonl','cpu.log','exit_code')},
 'limitations':['Python-level weight/network guards are not OS-level sandbox proof',
 'Segmented IDs are not asserted equivalent to canonical chat tokenization',
 'No model inference, sampler/adapter isolation, reward validity or transfer evidence']}
with (B/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
lines=['| split | 任务数 | 最大任务token | draft输入上界 | review输入上界 | 最大Proposer输入 |',
       '| --- | ---: | ---: | ---: | ---: | ---: |']
for x in table:lines.append('| '+ ' | '.join(str(x[k]) for k in ('split','tasks','max_task_tokens','max_draft_bound','max_review_bound','max_proposer_input'))+' |')
report=f'''# 真实任务输入合同：一次仅tokenizer的CPU检查

**PASS：176个既有候选ID全部保留，541项控制通过。没有模型权重加载、GPU、前向/反向、判分或参数更新。**

目的不是再验证四状态toy，而是检查未来语言任务的真实tokenizer、两阶段输入长度、
删除恢复与组件独立接口。只用现有缓存加载一次tokenizer；无下载、安装或重试。
worker及launcher均exit0，耗时{r['elapsed_seconds']:.2f}秒（120秒上限），
进程峰值RSS约{r['peak_RSS_KiB']/1024:.2f}MiB，地址空间上限2GiB。

## 实际检查

- 固定Qwen tokenizer三资产SHA、现有IFEval数据SHA与候选划分SHA，前后均一致。
- 全176任务，父/单槽位替换/联合替换四种Harness；每种一条draft输入和两条固定
  512-token ASCII第一稿对应的review输入，共2112个夹具输入。
- 另有352项父槽位恢复检查；每项重建输入并与父槽位对应输入的完整IDs比较。
- draft只读任务和draft槽位；改review槽位时draft输入hash不变。
- 两个Proposer上下文只接受任务、同一不可变父Harness与目标槽位名。API没有另一个
  已采样子组件参数。这是静态数据依赖证据，**不是实际采样随机流独立性的证明**。
- 空串、超64-token串及chat控制符在每个槽位独立回退至父文本；没有联合拒绝重采样。
  未来训练仍须保存原采样序列/终止token/mask/完整logprob；本次未实现训练器。

## 输入上界与数据保留

上界按固定模板分段token数+槽位最大64+review第一稿最大512相加，未根据模型成绩
筛题，未换任务ID或改变约束。所有候选任务的完整输入上界最大{r['max_executor_bound']}，
Proposer实际固定上下文最大{r['max_proposer_input']}，均低于原2048输入限制。

{chr(10).join(lines)}

这是**输入长度**结论，不保证512个输出token能完成全部自然语言内容/篇幅要求。
OOD prompt文本仅用于冻结数据的静态长度/模板检查，没有模型输出、奖励或响应反馈。

## 一个不能隐藏的表示区别

“先生成512tokens→解码文本→完整review重新分词”并不由数字512自动给出严格上界。
候选实现将真实chat模板的固定片段分词，插入独立canonical槽位IDs与保留的第一稿
生成IDs，再拼成review输入。如此长度可加，第一稿不会因文本重新分词而暗中变长。
任务和完整渲染文本的解码一致性在全部夹具中通过。

但在2112个固定输入中，{r['canonical_full_string_tokenization_differences']}个的IDs与完整文本
canonical重分词不同；这来自预先固定的重复ASCII长稿和分段边界，**不是模型输出的
发生率估计**。相同解码文本也可能是不同模型输入，不能宣称行为、概率或质量等价。
以`hello`单独分词和分片分词构造的控制也展示同文不同IDs；输入cache必须绑定完整
实际IDs、renderer修订和Executor身份。原哈希缓存审计不是这个真实renderer的性能证据。

候选renderer另存版本，不替换任何旧实验。若以后选择canonical重分词路径，必须
另证相应长度包络并明确费用；不能把本次839上界搬过去，也不能用联合超长筛选
悄悄改变组件分布。若采用分段路径，需固定该输入表示，并在能力探针中检验效果。

## 保护、复现与缺口

`USE_TORCH/USE_TF/USE_FLAX=0`，执行末核对三框架不在sys.modules；仅调用
AutoTokenizer。加载前屏蔽socket连接/DNS，Python open审计拒绝权重/checkpoint后缀。
这些是Python层防误用措施，不是OS沙箱或对原生扩展所有系统调用的证明。源码无模型
实例/GPU接口；本次所有模型/forward/backward/判分/更新/付费API计数均0。

实际包版本：transformers {r['versions']['transformers']}、tokenizers {r['versions']['tokenizers']}、
jinja2 {r['versions']['jinja2']}。资产/依赖/冻结源码/数据/划分hash保存在RESULTS.json与
PREPARED.json。AUDIT.json只读核对原进度行、全部ID、计数与源码，未再次加载tokenizer。

尚缺真实generation输出处理、EOS/控制token终止与计费、adapter隔离、RNG/完整score
保存、物理KV/缓存一致性、任务语义效用、模型能力、RL与迁移。这里没有最终真实
Harness runner，也没有训练收益或论文完成结果。IFEval形式约束与内容有用性缺口
仍需在下一项模型实验前明确，不能靠长度检查通过替代。

**GO：这个候选输入合同的离线准备。MODIFY：冻结输入表示、生成终止规则和有成本的
任务效用后再审能力探针。STOP：今夜模型/GPU/训练及所有已失败实验的自动恢复。**

完整文件：[计划](PLAN.md)、[实现](render.py)、[逐任务进度](progress.jsonl)、
[结果及全部控制](RESULTS.json)、[原始日志](cpu.log)、[独立审计](AUDIT.json)。
'''
with (B/'REPORT.md').open('x') as f:f.write(report)
print(json.dumps({'status':audit['status'],'tasks':len(progress),'controls':541,
 'max_executor_bound':r['max_executor_bound'],'max_proposer_input':r['max_proposer_input']}))
