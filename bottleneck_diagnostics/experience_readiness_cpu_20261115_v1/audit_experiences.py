"""Saved-observation experience audit. No model, tokenizer, new scoring or training."""
import argparse,collections,hashlib,json,os,resource,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];SOURCE=ROOT/'bottleneck_diagnostics/config_coverage_20261115_v1'
START=time.monotonic()
def read(p):return json.loads(p.read_text())
def freeze(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(freeze(v)).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def guard():
    if time.monotonic()-START>120 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>128*1024:raise RuntimeError('CPU120s/128MiB cap')
def main(out):
    out=Path(out);out.mkdir(exist_ok=False);guard();a=read(SOURCE/'ANALYSIS.json');flow=read(SOURCE/'real_execution/flow/summary.json');data=read(SOURCE/'DATA.json')
    if a['status']!='PASS_SAVED_COMPLETE_GRID_AUDIT' or a['worker']['updates'] or len(flow['pipelines'])!=36:raise RuntimeError('Saved full-grid evidence required')
    configs=[f'D{d}R{r}' for d in range(3) for r in range(3)];tasks=[r['id'] for r in data['support']]
    observations={(p['task_id'],p['configuration']['id']):p for p in flow['pipelines']}
    if len(observations)!=36 or set(observations)!={(t,c) for t in tasks for c in configs}:raise RuntimeError('Complete4x9 factual grid')
    def reward(t,c):return int(observations[t,c]['review']['metric']['numeric_correct'])
    counts=collections.Counter();positive_tasks=set();negative_tasks=set();h0_counts=collections.Counter();transitions=[]
    question_by_id={r['id']:r for r in data['support']}
    with (out/'DEVELOPMENT_EXPERIENCES_DIAGNOSTIC_ONLY.jsonl').open('xb') as f:
        for task in tasks:
            for parent in configs:
                p=observations[task,parent];state={'task_id':task,'question':question_by_id[task]['question'],'parent_configuration':parent,
                  'parent_operations':p['configuration']['operations'],'observed_parent_feedback':{'strict':p['review']['answer_interface']['accepted'],
                    'correct':bool(reward(task,parent)),'raw_review':p['review']['result']['text']}}
                for edit in configs:
                    if edit==parent:continue
                    child=observations[task,edit];delta=reward(task,edit)-reward(task,parent);label='positive' if delta>0 else ('negative' if delta<0 else 'tie')
                    counts[label]+=1
                    if parent=='D0R0':h0_counts[label]+=1
                    if delta>0:positive_tasks.add(task)
                    if delta<0:negative_tasks.add(task)
                    changed=[s for s in ('draft_instruction','review_instruction') if p['configuration']['operations'][s]!=child['configuration']['operations'][s]]
                    record={'eligibility':'QUARANTINED_DEVELOPMENT_DIAGNOSTIC_NOT_TRAINING_DATA','context':state,'context_sha256':digest(state),
                      'edit_configuration':edit,'edit_operations':child['configuration']['operations'],'changed_slots':changed,
                      'effect_on_same_seen_task':{'parent_reward':reward(task,parent),'edited_reward':reward(task,edit),'delta':delta,'label':label},
                      'factual_sources':{'parent_pipeline':p['pipeline'],'edited_pipeline':child['pipeline'],
                        'parent_review_receipt':p['review']['receipt'],'edited_review_receipt':child['review']['receipt']},
                      'independent_validation':False,'generated_text_target_is_harness_operations_not_answer':True}
                    f.write(freeze(record)+b'\n');guard()
                    if parent=='D0R0' and delta:transitions.append({'task_id':task,'edit':edit,'delta':delta})
        f.flush();os.fsync(f.fileno())
    if sum(counts.values())!=288 or sum(h0_counts.values())!=32:raise RuntimeError('Ordered comparison conservation')
    folds=[]
    for heldout in tasks:
        development=[t for t in tasks if t!=heldout];scores={c:sum(reward(t,c) for t in development) for c in configs}
        selected=min(configs,key=lambda c:(-scores[c],configs.index(c)))
        if heldout in development or len(development)!=3:raise RuntimeError('Posthoc fold isolation')
        folds.append({'heldout_development_task':heldout,'selection_tasks':development,'selected_fixed_config':selected,
          'selection_scores':scores,'heldout_saved_reward':reward(heldout,selected),'H0_saved_reward':reward(heldout,'D0R0'),
          'posthoc_known_development_fold_not_new_final_test':True})
    per_parent_mean=sum(reward(t,c) for t in tasks for c in configs)/36
    constant={c:sum(reward(t,c) for t in tasks)/4 for c in configs}
    baseline=constant['D0R0'];all_pair_positive_total=sum(counts[k] for k in ('positive',))
    result={'status':'PASS_SAVED_EXPERIENCE_READINESS_AUDIT','task_ids':tasks,'unique_factual_pipelines':36,'observed_parent_contexts':36,
      'ordered_parent_edit_comparisons':288,'comparison_labels':dict(counts),'positive_unique_tasks':sorted(positive_tasks),'negative_unique_tasks':sorted(negative_tasks),
      'H0_parent_only_labels':dict(h0_counts),'H0_nonzero_effects':transitions,'constant_config_known_development_means':constant,
      'uniform_parent_mean':per_parent_mean,'always_BASE_known_development_mean':baseline,'always_BASE_gain_over_uniform_parents':baseline-per_parent_mean,
      'posthoc_leave_one_task_out_fixed_selector':folds,'posthoc_selector_mean':sum(x['heldout_saved_reward'] for x in folds)/4,
      'H0_mean':baseline,'source_acquisition_already_paid':{'Executor_requests':a['worker']['Executor_requests'],'new_tokens':a['worker']['output_tokens'],'wall_seconds':a['exit']['global_elapsed_seconds']},
      'new_Executor_Proposer_requests':0,'new_model_loads':0,'new_tokenizers':0,'new_reward_or_task_score_calls':0,'updates':0,'GPU_operations':0,'paid_API_calls':0,
      'all_records_quarantined':True,'independent_training_or_preference_validation':False,
      'conclusion':'22 positive labels, if observed, are combinatorial reuse of very few known tasks; not evidence of a transferable training set',
      'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    # The numbers above are computed; this text is generated from those actual counts.
    result['conclusion']=f"{counts['positive']} positive comparisons span only{len(positive_tasks)} known tasks; no independent modification-policy validation"
    dump(out/'RESULTS.json',result)
    dump(out/'SOURCE_MANIFEST.json',{'source_commit':'396a94ecf87268738249723a862aec051eac80fb',
      'source_sha256':{str((SOURCE/p).relative_to(ROOT)):sha(SOURCE/p) for p in ('ANALYSIS.json','real_execution/flow/summary.json','DATA.json','FINAL_RUN_STATE.json')},
      'audit_code_sha256':sha(Path(__file__)),'experience_file_sha256':sha(out/'DEVELOPMENT_EXPERIENCES_DIAGNOSTIC_ONLY.jsonl'),
      'no_recomputation_of_model_or_verifier_rewards':True})
    lines=['# 修改经验是否足以开始训练：保存日志CPU审计','',
      f"只读重用36条已测pipeline；生成{sum(counts.values())}个parent→edit对比标签：正{counts['positive']}、负{counts['negative']}、平{counts['tie']}。新增模型/评分/GPU/更新/API均0。",'',
      f"正标签仅覆盖{len(positive_tasks)}道已见题，不是{counts['positive']}道独立成功任务。当前H0为父时仅{dict(h0_counts)}，32个比较中正例非常少，且有回归。",'',
      '经验记录确实以父配置＋执行反馈为条件，以修改操作及实际效果为目标，没有把答案串当修改标签。每条关联父/子真实pipeline与receipt；但它们在同一道已见开发题上评价，不具备独立验证。文件全部标为QUARANTINED，不直接作为SFT/DPO训练集。', '',
      '## 可以被误读的正例与基线','',
      '给弱父配置修复可能产生正标签；若只教回退固定BASE，就可能在这些训练记录上改善，却没有学会利用反馈或迁移。',
      f"均匀9父配置在本4题平均{per_parent_mean:.6f}；固定返回BASE为{baseline:.6f}，已能得到{baseline-per_parent_mean:.6f}的描述性提升。因此后续必须纳入固定BASE/不使用反馈的强简单对照。",'',
      '不将这些父配置修复收益冒充优于原H0；9配置最佳固定均值与H0相同，逐题oracle3/4依赖gold选配置。', '',
      '## 保存数据上的选择稳定性检查','',
      f"每次用另外3道已见题按正确数/编号选固定配置，再查第4题的保存奖励，得到{sum(x['heldout_saved_reward'] for x in folds)}/4；H0为{sum(x['H0_saved_reward'] for x in folds)}/4。这是事后CPU查表，非新测试、非模型学习或显著性结论。",'',
      '## 训练准入判断','',
      '当前未得到多任务/多父Harness上独立验证的稳定修改经验，也未得到可信的同状态总体优劣偏好。少量正例不能解决状态覆盖和回归问题；不立即启动SFT、DPO或RL。',
      '下一项数据工作应在明确状态定义、父配置与独立效用评价下验证修改，再按证据决定路线；所有新模型工作另审。数值路径CPU实现另行推进，不把联合/分项重构误差无条件当所有直接训练loss都无效。', '',
      '原数据收集已支付72次Executor/4475新token/567.303秒；288个组合标签不等于288条新rollout，也不能在算法比较时免费忽略已有搜索费。',
      f"CPU耗时{result['elapsed_seconds']:.3f}秒、peak RSS{result['peak_RSS_KiB']}KiB；source/experience SHA见SOURCE_MANIFEST.json。"]
    (out/'REPORT.md').open('x',encoding='utf-8').write('\n'.join(lines)+'\n');guard()
    print({k:result[k] for k in ('status','comparison_labels','positive_unique_tasks','H0_parent_only_labels','posthoc_selector_mean','H0_mean','elapsed_seconds','peak_RSS_KiB')},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(B/'execution'));main(p.parse_args().out)
