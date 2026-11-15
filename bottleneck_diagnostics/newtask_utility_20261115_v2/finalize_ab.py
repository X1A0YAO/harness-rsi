"""Final immutable resource receipt and A/B evidence summary; no inference."""
import json,time
from utility_common import B,ROOT,CAPS,read,sha,dump
def main():
    a=read(B/'ANALYSIS.json');scope=read(B/'EXECUTION_SCOPE.json');b=read(ROOT/'bottleneck_diagnostics/training_numerics_cpu_20261115_v1/RESULTS.json')
    final={'status':'COMPLETE_WAIT_REVIEW_NO_TRAINING','run_id':scope['run_id'],'initial_reservation':'RUN_STATE.json','caps':CAPS,
      'actual':{'model_loads':1,'requests':a['worker']['high_level_requests'],'Executor_requests':a['worker']['Executor_requests'],
      'Proposer_requests':8,'input_tokens':a['worker']['input_tokens'],'output_tokens':a['worker']['output_tokens'],
      'model_wall_seconds':a['exit']['global_elapsed_seconds'],'parameter_updates':0,'backwards':0,'paid_API_calls':0,'model_retries':0},
      'A_interface_screen':a['interface_screen_pass'],'A_exploratory_signal':a['exploratory_H2_signal'],
      'B_CPU_status':b['status'],'B_GPU_executed':False,'B_GPU_proposal_requires_review':True,'formal_training_started':False,
      'cleanup_confirmed':read(B/'real_supervision/supervisor.json')['cleanup']['confirmed_no_live_owned'],'old_automation_remains_paused':True,
      'completed_unix':time.time(),'source_reports':{'A':sha(B/'REPORT.md'),'B':sha(ROOT/'bottleneck_diagnostics/training_numerics_cpu_20261115_v1/REPORT.md')}}
    dump(B/'FINAL_RUN_STATE.json',final)
    lines=['# 2026-11-15 A/B线结果总览','',
      '用户已批准本次独立新题pilot与CPU数值检查；讨论稿的旧“尚未批准”状态不再适用于这些范围。未启动任何正式训练或独立GPU数值检查。', '',
      '## A：独立新题、冻结模型效用','',
      f"{a['worker']['pipeline_count']}条新执行完整pipeline，{a['worker']['high_level_requests']}请求、{a['worker']['output_tokens']}新token、{a['exit']['global_elapsed_seconds']:.3f}秒，1次模型加载、0更新/反向/API/模型重试。8support+16query在评价前固定，旧题及重复排除，query选择前隔离。",'',
      '|配置|support正确|query格式|query正确|相对H0救回/回归/净增益|','|---|---:|---:|---:|---|']
    for c,q in a['query'].items():
        s=a['support'][a['selection']['selected'] if c=='H2' else c];p=a['paired_query'].get(c)
        lines.append(f"|{c}|{s['correct']}/8|{q['strict']}/16|{q['correct']}/16|{p if p else '参考'}|")
    lines += ['',f"接口筛查：{a['interface_screen_pass']}；H2前瞻探索信号：{a['exploratory_H2_signal']}。这些不是统计显著性或训练准入。单seed、有限操作目录、费用不等；未证明学习/等预算方法优劣/迁移。",'',
      'A详情与逐题/全部费用：[REPORT.md](REPORT.md)、ANALYSIS.json、完整请求/响应/trace/资源日志。新query此后属于开发证据，不能当最终测试。', '',
      '## B：CPU数值检查单独记录','',
      f"CPU耗时{b['elapsed_seconds']:.3f}秒，peak RSS{b['peak_RSS_KiB']}KiB；fp64行求和误差{b['synthetic_fp64_checks']['sum_of_rows']:.3g}、有限差分误差{b['synthetic_fp64_checks']['finite_difference_relative_l2']:.3g}，通过≤1e−8。", 
      f"保存数组仍复现B/A误差{b['saved_metrics']['B']['relative_l2']:.8%}、C/A误差{b['saved_metrics']['C']['relative_l2']:.8%}。参数顺序/shape/实际float32上游权重/reduction与合成loss scaling核对未消除此失配。完整双logit上游残差缺失，不能推测。",'',
      'B详情：[CPU报告](../training_numerics_cpu_20261115_v1/REPORT.md)。独立GPU待审方案最多32 pair前向、18参数反向、1logit导数、1加载+1快照安装、600秒、0更新，不借用A预算；未执行。', '',
      '## 建议','',
      'MODIFY；正式训练STOP。A的实际格式与收益决定是否值得扩大独立验证，不能替代B；B CPU数学通过不能宣称真实NF4路径修复或证明任务有效。先审阅两线证据，再决定新的具体小诊断；不自动恢复旧六小时矩阵。', '',
      '所有旧数据保留；v1数据准备失败及v2修复单独保留，没有失败GPU模型重试。完整归档含这两个准备版本和B线报告，不上传模型缓存/旧adapter/大梯度数组。资源账本FINAL_RUN_STATE.json及flow/ledger.jsonl，源码/data/授权封存与逐token根调用守恒有效。GitHub提交/远端SHA核验见本地SYNC_RECEIPT.json。']
    (B/'REPORT_AB.md').open('x',encoding='utf-8').write('\n'.join(lines)+'\n')
    with (B/'WORK_LOG.md').open('a',encoding='utf-8') as f:f.write('\n## 实验与分析结束\n\n'+json.dumps(final['actual'],ensure_ascii=False)+'\n\nA/B报告和终态资源账本已保存；模型清理完成，正式训练及独立GPU数值检查均未执行。\n')
    print({'status':final['status'],'actual':final['actual'],'A_screen':a['interface_screen_pass'],'A_signal':a['exploratory_H2_signal'],'B_GPU':False},flush=True)
if __name__=='__main__':main()
