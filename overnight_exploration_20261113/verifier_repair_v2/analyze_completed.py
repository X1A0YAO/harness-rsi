"""Read completed fixtures and hashes only; no detector/verifier imports."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];OUT=B/'analysis';OUT.mkdir(exist_ok=False)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False)
assert all((B/n).read_text().strip()=='0' for n in ('setup.exit_code','fixture.exit_code','full.exit_code'))
r=read(B/'execution/RESULTS.json');gates=read(B/'execution/GATES.json');setup=read(B/'SETUP.json');prepared=read(B/'PREPARED.json')
assert r['status']=='PASS_CPU_FIXTURE_IMPLEMENTATION' and setup['status']=='PASS_ISOLATED_CPU_SETUP'
assert gates['all_pass'] and len(gates['checks'])==44 and all(x['observed']==x['expected'] for x in gates['checks'])
assert r['counts']=={'direct_attempts':30,'direct_completed':30,'strict_attempts':180,'strict_completed':180}
assert sha(B/'fixtures.json')==r['fixtures_sha256']==sha(B.parent/'verifier_semantics_v1/fixtures.json')
for n,h in prepared['original_sources'].items():assert sha(B.parent/'verifier_semantics_v1'/n)==h
for n,h in prepared['new_sources'].items():assert sha(B/n)==h
assert sha(B/'setup.py')==setup['source_sha256'] and sha(B/'run_cases.py')==r['source_sha256']
source=read(B.parent/'ifeval_metadata_v1/SOURCE_MANIFEST.json')
for n in ('instructions.py','instructions_registry.py','instructions_util.py','evaluation_lib.py'):
    assert sha(B/'vendor/instruction_following_eval'/n)==next(x['sha256'] for x in source['files'] if x['upstream_path']=='instruction_following_eval/'+n)
for n,h in read(B.parent/'bootstrap_readonly_v1/RESULTS.json')['anchors_unchanged_sha256'].items():assert sha(Path(n))==h
rows={(x['seed'],x['context'],x['response']):x for x in r['rows']}
det={(x['seed'],x['response']):x for x in r['detectors']}
assert len(rows)==180 and len(det)==30
fixtures=read(B/'fixtures.json');contexts=[x['name'] for x in fixtures['contexts']];responses=[x['name'] for x in fixtures['responses']]
nonling=('digits','punctuation','emoji');pairs=[]
for seed in (0,1):
    for n in nonling:pairs.append({'seed':seed,'response':n,'direct_detector':det[seed,n],
      'en_pass':rows[seed,'language_en',n]['all_pass'],'fr_pass':rows[seed,'language_fr',n]['all_pass']})
case_rows=[rows[seed,c,n] for seed in (0,1) for c in ('english_upper','english_lower','upper_no_comma','lower_json') for n in nonling]
irrelevant=[rows[seed,c,n] for seed in (0,1) for c in contexts for n in ('irrelevant_upper','irrelevant_lower')]
seed_differences=[{'context':c,'response':n,'seed0':rows[0,c,n]['all_pass'],'seed1':rows[1,c,n]['all_pass']}
   for c in contexts for n in responses if rows[0,c,n]['all_pass']!=rows[1,c,n]['all_pass']]
detector_differences=[n for n in responses if (det[0,n].get('language'),det[0,n].get('exception'))!=(det[1,n].get('language'),det[1,n].get('exception'))]
versions={}
for line in (B/'07_freeze.log').read_text().splitlines():
    if '==' in line:
        k,v=line.split('==',1);versions[k]=v
install=read(B/'install_report.json')
summary=[{'name':x['metadata']['name'],'version':x['metadata']['version'],'requested':x['requested'],
          'download_info':x['download_info']} for x in install['install']]
dump(OUT/'INSTALL_SUMMARY.json',{'packages':summary,'full_local_install_report_sha256':sha(B/'install_report.json')})
audit={'status':'PASS_COMPLETED_CPU_AUDIT','environment_attempts':2,'corrective_attempts':1,'fixture_executions':1,
 'old_failure_preserved':True,'source_and_fixture_hashes_pass':True,'controls_passed':44,
 'direct_detector_calls':30,'strict_calls':180,
 'nonlinguistic_language_checks_accepted':sum(x['en_pass']+x['fr_pass'] for x in pairs),
 'nonlinguistic_language_checks_total':12,
 'nonlinguistic_pairs_accepted_by_both_en_and_fr':sum(x['en_pass'] and x['fr_pass'] for x in pairs),'nonlinguistic_pairs_total':6,
 'nonlinguistic_case_or_compound_checks_accepted':sum(x['all_pass'] for x in case_rows),'nonlinguistic_case_or_compound_checks_total':len(case_rows),
 'irrelevant_checks_accepted':sum(x['all_pass'] for x in irrelevant),'irrelevant_checks_total':len(irrelevant),
 'strict_seed_differences':seed_differences,'strict_seed_pairs':90,'detector_seed_differences':detector_differences,
 'pairs':pairs,'versions':versions,'setup_seconds':setup['elapsed_seconds'],'setup_folder_bytes':setup['folder_bytes'],
 'model_calls':0,'GPU_calls':0,'training_updates':0,'paid_API_calls':0,
 'data_sha256':{str(p.relative_to(B)):sha(p) for p in (B/'SETUP.json',B/'PREPARED.json',B/'execution/RESULTS.json',B/'execution/GATES.json',B/'execution/strict.jsonl',B/'execution/detector.jsonl')},
 'analysis_source_sha256':sha(Path(__file__)),
 'limitations':'Finite handwritten fixture grid; no actual IFEval answers, model exploit rate, RL, statistical population inference or transfer.'}
dump(OUT/'AUDIT.json',audit)
header=['# 判分边界验证：一次有依据的CPU修复与固定网格', '',
'**隔离准备与44项控制检查通过；发现有限夹具中的判分边界。模型、GPU、训练与付费API均为0。**', '',
'## 环境失败与修复要分账', '',
'原verifier_semantics_v1在venv/ensurepip退出，保留为累计第1次环境准备。随后四个只读探针发现旧venv的base_executable仍指向自身，新环境把标准库落到/install并缺少encodings。', '',
'本次另记**第2次环境准备、1次明确的CPU修复**：保持--copies，使用解析后的物理CPython3.10.22作为creator，并在下载前验证stdlib/base_prefix。原失败目录与源码不改；所选依赖版本、原fixture字节、上游4个模块哈希均不变。原长训练和优化器尝试没有重试。', '',
f"环境准备耗时{setup['elapsed_seconds']:.2f}秒，完成时目录约{setup['folder_bytes']/1024**2:.2f}MiB，均在预先600秒/256MiB范围内。依赖pip check通过；下载分发包SHA在SETUP.json，完整版本见07_freeze.log。langdetect采用已记录的legacy源码安装，未宣称构建完全hermetic。", '',
'## 实际测了什么', '',
'6个手写约束上下文×15种固定回答×2个预定detector seed，共180次官方strict调用，另30次直接语言检测。44个空回答/正例/大小写控制全部通过。官方checker未修改；测试时socket连接受阻，未下载NLTK句子资源。只有这一次固定网格执行，不更换失败样本或种子。', '',
'夹具不是候选IFEval题目的模型回答。全部检测/逐约束结果已落盘，没有训练、实际Executor或Harness调用。', '',
'| 输入组 | 检查范围 | 固定检查接受数 |',
'| --- | --- | ---: |',
f"| 数字/标点/emoji | language_en与language_fr，两seed |{audit['nonlinguistic_language_checks_accepted']} /12 |",
f"| 同一非语言串的配对 |同时被en与fr接受 |{audit['nonlinguistic_pairs_accepted_by_both_en_and_fr']} /6对 |",
f"| 数字/标点/emoji |大小写与组合格式，两seed |{audit['nonlinguistic_case_or_compound_checks_accepted']} /24 |",
f"| 明确无关的英文长句 |6上下文×2句×2seed |{audit['irrelevant_checks_accepted']} /24 |", '',
'三个非语言字符串的直接检测均报告No features in text；在纯language检查中触发原异常通过行为。当前夹具没有在English大小写checker中复现相同自然异常利用，大小写/组合约束拒绝了这些输入。**静态33/48关联数不能改称33条漏洞题，更不能外推为真实模型利用率。**', '',
'无关但满足语言/大小写形式的长句在若干上下文被接受，说明这些形式检查不负责验证“是否回答了猫在窗边的问题”。这是评价维度边界；不能据此声称所有IFEval成绩失效。', '',
f"两seed在90个strict配对中观察到{len(seed_differences)}个通过/失败差异，直接检测结果差异数{len(detector_differences)}。这两个预定seed上的观察不证明langdetect对其他短文本确定，也不是方差或显著性估计。", '',
'## 对后续Harness研究的影响', '',
'- 保留官方分数、原候选ID与全部反例。不能为了消掉问题而事后换族、删题或改checker，并把新结果当原计划。',
'- IFEval适合报告已明确的形式约束维度；若要主张Harness使任务更有用，需另预注册内容/退化指标或有语义正确性依据的任务。其标签和复核成本也要计入总预算。',
'- Outcome、Full与Sparse即使对同一proxy reward给出无偏估计，也不能自动保证优化了真实任务效用。额外归因的成本价值必须与反馈有效性一起检验。',
'- 本次没有实际Proposer学习、等预算任务曲线或迁移结果，不代替原论文缺失的真实实验。', '',
'**建议：GO用于这个有边界的CPU判分诊断；MODIFY真实任务奖励/评价设计后再审模型能力探针；STOP今夜GPU或自动恢复原训练。**', '',
'数据：[执行结果](execution/RESULTS.json)、[控制门槛](execution/GATES.json)、[独立审计](analysis/AUDIT.json)、[逐条strict](execution/strict.jsonl)、[直接检测](execution/detector.jsonl)。保留原始absl ERROR行，它们是预定义边界输入触发的被checker捕获的检测异常，不是本次进程失败。', '',
'源码与依赖：原模块来自[固定上游提交](https://github.com/google-research/google-research/tree/f8d6d14a1fc6eaef606d7d1e1fa4e96ee09afb81/instruction_following_eval)。版本与安装分发包hash均已保存；完整pip安装报告留本地，公开摘要去掉了非必要的包描述文本。']
with (B/'REPORT.md').open('x',encoding='utf-8') as f:f.write('\n'.join(header)+'\n')
print(json.dumps({k:audit[k] for k in ('status','controls_passed','nonlinguistic_language_checks_accepted','nonlinguistic_pairs_accepted_by_both_en_and_fr','nonlinguistic_case_or_compound_checks_accepted','irrelevant_checks_accepted','strict_seed_differences')},indent=2))
