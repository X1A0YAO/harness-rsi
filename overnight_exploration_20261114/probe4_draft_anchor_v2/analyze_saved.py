"""Saved records only. No tokenizer, model, task scoring, or updates."""
import json
from anchor_common import B,read,dump,verify
def cell(rows):
    return {'requests':len(rows),'accepted':sum(r['answer_interface']['accepted'] for r in rows),
      'correct':sum(r['metric']['numeric_correct'] for r in rows),'output_tokens':sum(len(r['result']['generated_ids']) for r in rows),
      'EOS':sum(r['result']['finish_reason']=='eos' for r in rows),'length':sum(r['result']['finish_reason']=='length' for r in rows),
      'raw':[{'task_id':r['task_id'],'receipt':r['receipt'],'text':r['result']['text'],'accepted':r['answer_interface']['accepted'],'metric':r['metric']} for r in rows]}
def main():
    verify();exit_info=read(B/'REAL_EXIT.json');worker=read(B/'real_execution/worker_summary.json');controller=read(B/'real_supervision/controller_summary.json')
    if exit_info['status']!='COMPLETE' or controller['status']!='COMPLETE':raise RuntimeError('Not complete')
    flow=read(B/'real_execution/flow/summary.json');rows=flow['responses'];n=worker['high_level_requests'];queries=flow['requests']
    if len(rows)!=len(queries) or n!=len(rows) or n!=(32 if flow['stage_B_executed'] else 8):raise RuntimeError('Receipt conservation')
    if sum(len(r['result']['generated_ids']) for r in rows)!=worker['output_tokens'] or worker['root_forward_attempts']!=worker['output_tokens']:raise RuntimeError('Token conservation')
    if sum(len(q['input_ids']) for q in queries)!=worker['input_tokens'] or worker['input_tokens']+worker['output_tokens']-n!=worker['root_fed_tokens']:raise RuntimeError('Fed conservation')
    cells={}
    for stage in ('A','support','query'):
        subset=[r for r in rows if r['metadata']['kind']==('historical_review' if stage=='A' else 'new_review') and (stage=='A' or r['phase']==('initial' if stage=='support' else 'query'))]
        cells[stage]={c:cell([r for r in subset if r['metadata']['condition']==c]) for c in ('PRESENT','EMPTY')}
    pairs=[]
    for stage in cells:
        for p,e in zip(cells[stage]['PRESENT']['raw'],cells[stage]['EMPTY']['raw']):
            if p['task_id']!=e['task_id']:raise RuntimeError('Task pairing')
            pairs.append({'stage':stage,'task_id':p['task_id'],'PRESENT_correct':p['metric']['numeric_correct'],'EMPTY_correct':e['metric']['numeric_correct'],
              'delta_EMPTY_minus_PRESENT':int(e['metric']['numeric_correct'])-int(p['metric']['numeric_correct'])})
    samples=[read(B/'real_supervision/admission.json'),read(B/'real_supervision/final_memory.json')]
    samples.extend(json.loads(s)['snapshot'] for s in (B/'real_supervision/telemetry.jsonl').read_text().splitlines())
    costs=[]
    for phase in ('initial','query'):
        for c in ('PRESENT','EMPTY'):
            selected=[r for r in rows if r['metadata']['kind']=='new_review' and r['phase']==phase and r['metadata']['condition']==c]
            drafts=[r for r in rows if r['metadata']['kind']=='new_draft' and r['phase']==phase] if c=='PRESENT' else []
            used=selected+drafts;receipts={r['receipt'] for r in used}
            costs.append({'split':'support' if phase=='initial' else 'query','condition':c,'hypothetical_deployed_calls':len(used),
              'new_tokens_including_EOS':sum(len(r['result']['generated_ids']) for r in used),
              'input_tokens':sum(len(q['input_ids']) for q in queries if q['receipt'] in receipts),
              'excludes_other_arm_evaluation':True,'draft_cost_charged_to_PRESENT':True})
    result={'status':'PASS_SAVED_PROBE_ACCOUNTING','cells':cells,'paired':pairs,'treatment_gate_pass':flow['stage_A_gate_pass'],
      'stage_B_executed':flow['stage_B_executed'],'selection':flow['selection'],'pipeline_costs':costs,'worker':worker,'exit':exit_info,'controller':controller,
      'min_observed_headroom_gib':min(s['headroom_gib'] for s in samples),'host_samples':len(samples),'post_analysis_model_tokenizer_task_score_updates':0}
    dump(B/'ANALYSIS.json',result)
    lines=['# Probe4 draft 内容存在/清空诊断','',f"执行 COMPLETE：{n} 请求、{worker['output_tokens']} 新 token、{exit_info['global_elapsed_seconds']:.3f} 秒，1次加载、0更新/重试/付费API。",'',
      '这是第四且最后一个额外模型探针；不恢复长训练，不增开第五个。', '', '|阶段|条件|严格接受|数值正确|新token|', '|---|---|---:|---:|---:|']
    for stage in cells:
        for c,v in cells[stage].items():lines.append(f"|{stage}|{c}|{v['accepted']}/{v['requests']}|{v['correct']}/{v['requests']}|{v['output_tokens']}|")
    lines += ['',f"阶段A新 EMPTY 联合4/4 gate：{'PASS' if flow['stage_A_gate_pass'] else 'FAIL'}；阶段B实际执行：{flow['stage_B_executed']}。",'',
      'PRESENT生成ID复现前轮；EMPTY只删除原draft内容段，未更改解析器、footer、fewshot和review指令。保留DRAFT空字段与提及draft的原指令。',
      '历史A只测给定旧draft下的条件效应，不能按单次review费用报告完整draft+review流程。新题才实际生成draft并完整计费。', '',
      '## 逐题结果','', '|阶段|题ID|PRESENT|EMPTY|奖励差EMPTY−PRESENT|', '|---|---|---:|---:|---:|']
    for x in pairs:lines.append(f"|{x['stage']}|{x['task_id']}|{int(x['PRESENT_correct'])}|{int(x['EMPTY_correct'])}|{x['delta_EMPTY_minus_PRESENT']}|")
    lines += ['', '## 解释边界','',
      '以上为同一冻结模型的贪心输出和既有严格数值接口，不是训练曲线、策略期望收益或已学习Proposer。官方train内预先划分的pilot题不等于官方test、任务族OOD或无预训练污染。',
      '若A未过则B全部缺失，不用剩余预算补样；若B已执行，则只按support选择且落盘后才访问query。两条件query全部披露，不按query重选。',
      '删除draft改变工作流依赖，超出原仅修改guidance目录的同一编辑空间；此效果不能直接归因于Full/Sparse-LOO信用机制。',
      '历史梯度数值失配仍未解决，0次反向和更新。缺少跨seed、未见任务族、等总费用学习对照，不能宣称ACL完整结果。', '',
      f"最小已观察commit余量{result['min_observed_headroom_gib']:.3f}GiB；完整请求、生成ID、strict packet、原gold metric、token trace和遥测保存在real_execution/与real_supervision/。", '',
      '## CPU修复记录','',
      'v1来源封存扫描错误地对保留的历史失败版本重新AST检查，命中了其旧语法错误；未进入CPU集成、未加载模型。v1代码和prepare.log保留。',
      'v2只对新增可执行文件AST检查，旧证据继续哈希封存，97项CPU控制通过。CPU worker模型加载字段为明确标注的假回调，不能计作Qwen执行。',
      '建议结合晨报给出整体MODIFY/STOP结论，而非以执行完成冒充科学gate通过。']
    (B/'REPORT.md').open('x').write('\n'.join(lines)+'\n')
    print({'status':result['status'],'requests':n,'stage_A_gate':flow['stage_A_gate_pass'],'stage_B':flow['stage_B_executed'],
      'cells':{k:{c:(v['accepted'],v['correct'],v['requests']) for c,v in x.items()} for k,x in cells.items()}},flush=True)
if __name__=='__main__':main()
