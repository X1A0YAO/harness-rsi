"""Read-only paired analysis, including episode-cluster uncertainty."""
import csv,math,random,statistics
from fm_common import B,ASSETS,ROOT,read,save,sha,verify
from fm_engine import NAMES
def quantile(v,p):
    v=sorted(v);i=(len(v)-1)*p;j=int(i);return v[j]+(v[min(j+1,len(v)-1)]-v[j])*(i-j)
def main():
    verify();o=B/'real_execution';s=B/'real_supervision'
    controller=read(s/'controller_summary.json');sup=read(s/'supervisor.json')
    pipes=[read(p) for p in sorted(o.glob('pipeline_*.json'))];query=[p for p in pipes if p['purpose']=='eval_query']
    summary=read(o/'EXPERIMENT_SUMMARY.json') if (o/'EXPERIMENT_SUMMARY.json').exists() else None
    policies=read(o/'EVALUATION_POLICY_SEAL.json') if (o/'EVALUATION_POLICY_SEAL.json').exists() else []
    episodes=read(ASSETS/'EVALUATION_EPISODES.json');epmap={k:e['episode'] for e in episodes for k in e['query_ids']}
    by={n:{p['task_id']:int(p['score']['correct']) for p in query if p['label']==n} for n in NAMES}
    comparisons=[('terminal_full','initial_full'),('terminal_full','H0'),('terminal_full','terminal_masked'),('initial_full','initial_masked')]
    paired={}
    for left,right in comparisons:
        keys=sorted(by[left].keys()&by[right].keys())
        if len(keys)!=64:continue
        rescues=[k for k in keys if by[left][k]>by[right][k]];regress=[k for k in keys if by[left][k]<by[right][k]]
        delta=[sum(by[left][k]-by[right][k] for k in keys if epmap[k]==i)/8 for i in range(8)]
        rng=random.Random(42);boot=[sum(delta[rng.randrange(8)] for _ in range(8))/8 for _ in range(20000)]
        n=len(rescues)+len(regress);m=min(len(rescues),len(regress))
        pvalue=min(1.,2*sum(math.comb(n,j) for j in range(m+1))/2**n) if n else 1.
        paired[left+'_minus_'+right]={'n':64,'rescues':rescues,'regressions':regress,'net':len(rescues)-len(regress),'accuracy_delta':(len(rescues)-len(regress))/64,'episode_deltas':delta,'episode_bootstrap_percentile95':[quantile(boot,.025),quantile(boot,.975)],'exact_item_McNemar_p_unadjusted':pvalue,'warning':'8 clusters; bootstrap unstable with few clusters; degenerate [0,0] with no observed variation does not prove equivalence. Item p assumes independent pairs, secondary p unadjusted.'}
    cells={};duplicate_matches=0
    for p in query:
        k=(p['task_id'],tuple(sorted(p['operations'].items())));v=(p['score'],p['draft']['generated_ids'],p['review']['generated_ids'])
        if k in cells:
            assert cells[k]==v,'Repeated frozen configuration disagreed';duplicate_matches+=1
        else:cells[k]=v
    choice=[];changes=[]
    for ep in episodes:
        for name in NAMES[1:]:
            rows=[r for r in policies if r['episode']==ep['episode'] and r['policy']==name]
            if not rows:continue
            r=rows[0];choice.append({'episode':ep['episode'],'policy':name,'actions':r['diagnostics']['argmax_actions'],'entropy':r['diagnostics']['entropy_by_slot'],'probabilities':r['behavior']['probabilities']})
        for suffix in ('full','masked'):
            a=[r for r in choice if r['episode']==ep['episode'] and r['policy']=='initial_'+suffix]
            b=[r for r in choice if r['episode']==ep['episode'] and r['policy']=='terminal_'+suffix]
            if a and b:
                a,b=a[0],b[0];changes.append({'episode':ep['episode'],'condition':suffix,'same_greedy_action':a['actions']==b['actions'],'entropy_delta':[y-x for x,y in zip(a['entropy'],b['entropy'])],'max_probability_change':max(abs(a['probabilities'][s][j]-b['probabilities'][s][j]) for s in (0,1) for j in range(3))})
    frequencies={n:{str(action):sum(tuple(r['actions'])==action for r in choice if r['policy']==n) for action in sorted({tuple(r['actions']) for r in choice if r['policy']==n})} for n in NAMES[1:]}
    same_action={suffix:sum(r['same_greedy_action'] for r in changes if r['condition']==suffix)/8 for suffix in ('full','masked')}
    result={'configuration_frequency_by_episode':frequencies,'initial_terminal_same_configuration_fraction':same_action,'status':controller['status'],'evaluation':None if summary is None else summary['evaluation'],'paired':paired,'choices':choice,'policy_changes':changes,'same_config_duplicate_executions_verified':duplicate_matches,'query_count':len({p['task_id'] for p in query}),'counter':None if summary is None else summary['counter'],'owned_cleanup':sup.get('cleanup'),'wall':read(B/'REAL_EXIT.json'),'exact_policy_expected_reward':None,'missing_reason':'No full nine-configuration counterfactual grid','source_adapter_hashes_after':{k:sha(ROOT/v['path']) for k,v in read(B/'ADAPTER_SOURCES.json').items()}}
    for k,v in read(B/'ADAPTER_SOURCES.json').items():assert result['source_adapter_hashes_after'][k]==v['file_sha256']
    save(B/'ANALYSIS.json',result)
    rows=[{'task_id':p['task_id'],'episode':epmap[p['task_id']],'policy':p['label'],'draft_operation':p['operations']['draft_instruction'],'review_operation':p['operations']['review_instruction'],'strict':p['score']['strict'],'correct':p['score']['correct'],'raw_draft':p['draft']['text'],'raw_final':p['review']['text']} for p in query]
    with (B/'PAIRED_OUTPUTS.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['task_id']);w.writeheader();w.writerows(rows)
    lines=['# 64题冻结adapter独立评价','',f'状态：**{controller["status"]}**。本轮0次反向、0次optimizer.step、0付费API；仅评价v6保存的初始及唯一6步终点。','',
      '64道query全部新选，排除旧8题、历史ID/已预留用途及规范化题目重复；按预先固定哈希，不用gold/输赢选题。GSM8K版本、ID、文本hash、排除来源见DATA_AUDIT.json及assets。','',
      '8个episode各共享2道新support及8道query。两adapter用同一父Harness反馈，全部策略封存后REAL才读取query gold。64题是配对题数，独立适配单位最多8个，不是64个。','',
      '|策略|正确/64|严格合法/64|','|---|---:|---:|']
    if summary:
        for n,v in summary['evaluation'].items():lines.append(f'|{n}|{v["correct"]}|{v["strict"]}|')
    lines+=['','主比较terminal_full−initial_full。其余为预声明次比较，未作多重检验校正。','', '|配对比较|救回|回归|净题数|episode bootstrap 95%|','|---|---:|---:|---:|---|']
    for n,v in paired.items():lines.append(f'|{n}|{len(v["rescues"])}|{len(v["regressions"])}|{v["net"]}|{v["episode_bootstrap_percentile95"]}|')
    lines+=['','逐题ID/输出见PAIRED_OUTPUTS.csv及原始pipeline；逐episode变化、配置、概率和熵见ANALYSIS.json。',
      '不确定性：20,000次seed42 episode簇bootstrap，只有8簇时区间不稳定；若没有观测差异，[0,0]只是经验bootstrap退化，不能证明总体等价。另给出的McNemar p假设题对独立，存在episode聚类时仅作辅助描述。','',
      f'重复同配置的fresh执行核验一致次数：{duplicate_matches}。相同配置成绩相同不记为学习提升。没有九格反事实，不报告精确策略期望。','',
      f'实际计数：{result["counter"]}。模型墙钟：{result["wall"]}。预算672 Executor、192 Proposer评分、一次加载、3小时、512MiB；CPU和同步时间单独核算。',
      '新训练、SFT、教师数据、重选checkpoint、额外种子均未执行。冻结基座及adapter来源校验保留，完整监督日志包含内存、显存和清理状态。','']
    primary=paired.get('terminal_full_minus_initial_full')
    decision='STOP' if controller['status']!='COMPLETE' else ('GO仅限进一步研究线索，尚需独立复验' if primary and primary['net']>0 else 'MODIFY：未观察到训练后相对初始的净贪心收益改善')
    lines+=['**'+decision+'。** 本轮结束停止，等待用户决定下一步，不追加训练。','']
    with (B/'REPORT.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    print(result['status'],result['evaluation'],decision)
if __name__=='__main__':main()
