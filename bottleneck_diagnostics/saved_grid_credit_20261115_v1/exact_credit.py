"""Exact rational estimator moments on an existing reward grid. No model dependencies."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import resource
import time
from fractions import Fraction as F

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
SOURCE = ROOT / 'bottleneck_diagnostics/config_coverage_20261115_v1'
START = time.monotonic()
ACTIONS = tuple(itertools.product(range(3), repeat=2))


def guard():
    if time.monotonic() - START > 120 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 128 * 1024:
        raise RuntimeError('CPU-only 120s / 128MiB bound')


def norm2(x):
    return sum((v * v for v in x), F(0))


def score(d, r):
    return tuple(F(int(a == d), 1) - F(1, 3) for a in range(3)) + tuple(F(int(a == r), 1) - F(1, 3) for a in range(3))


def truth(table):
    expected = sum((F(x) for row in table for x in row), F(0)) / 9
    return expected, tuple(sum(F(x) for x in table[d]) / 9 - expected / 3 for d in range(3)) + tuple(sum(F(table[d][r]) for d in range(3)) / 9 - expected / 3 for r in range(3))


def full(table, d, r):
    s = score(d, r)
    bd = sum(F(table[k][r]) for k in range(3)) / 3
    br = sum(F(table[d][k]) for k in range(3)) / 3
    return tuple((F(table[d][r]) - (bd if i < 3 else br)) * v for i, v in enumerate(s))


def distribution(table, method):
    if method == 'Outcome_RLOO_G2':
        for x in ACTIONS:
            for y in ACTIONS:
                diff = F(table[x[0]][x[1]] - table[y[0]][y[1]])
                yield F(1, 81), tuple(diff * (a - b) / 2 for a, b in zip(score(*x), score(*y)))
    else:
        for d, r in ACTIONS:
            g = full(table, d, r)
            if method == 'Full_marginal':
                yield F(1, 9), g
            elif method == 'Sparse_marginal_HT':
                for block in (0, 1):
                    yield F(1, 18), tuple(2 * v if i // 3 == block else F(0) for i, v in enumerate(g))
            else:
                raise ValueError(method)


def moments(table, method):
    dist = list(distribution(table, method))
    assert sum(p for p, _ in dist) == 1
    mean = tuple(sum((p * g[i] for p, g in dist), F(0)) for i in range(6))
    _, target = truth(table)
    bias = tuple(a - b for a, b in zip(mean, target))
    covariance = [[sum((p * (g[i] - mean[i]) * (g[j] - mean[j]) for p, g in dist), F(0)) for j in range(6)] for i in range(6)]
    variance = sum(covariance[i][i] for i in range(6))
    assert norm2(bias) == 0
    return {'mean': mean, 'bias_squared': norm2(bias), 'covariance': covariance, 'trace_variance': variance,
            'support_size': len(dist), 'second_moment': sum((p * norm2(g) for p, g in dist), F(0))}


def numeric_expected(table, logits):
    p = []
    for block in (logits[:3], logits[3:]):
        e = [math.exp(x - max(block)) for x in block]
        p.append([x / sum(e) for x in e])
    return sum(p[0][d] * p[1][r] * table[d][r] for d, r in ACTIONS)


def encode(x):
    if isinstance(x, F):
        return {'exact': str(x), 'float': float(x)}
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [encode(v) for v in x]
    return x


def save(path, obj):
    with path.open('x') as f:
        json.dump(encode(obj), f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def main(out):
    out.mkdir(exist_ok=False)
    a = json.loads((SOURCE / 'ANALYSIS.json').read_text())
    flow = json.loads((SOURCE / 'real_execution/flow/summary.json').read_text())
    assert a['status'] == 'PASS_SAVED_COMPLETE_GRID_AUDIT' and len(flow['pipelines']) == 36
    observed = {(p['task_id'], p['configuration']['id']): int(p['review']['metric']['numeric_correct']) for p in flow['pipelines']}
    assert len(observed) == 36
    for task, table in zip(a['task_ids'], a['matrix']):
        assert table == [[observed[task, f'D{d}R{r}'] for r in range(3)] for d in range(3)]
    methods = {'Outcome_RLOO_G2': 2, 'Full_marginal': 5, 'Sparse_marginal_HT': 3}
    rows = []
    max_fd = 0.0
    for task, table in zip(a['task_ids'], a['matrix']):
        expected, grad = truth(table)
        for j in range(6):
            plus, minus = [0.] * 6, [0.] * 6
            plus[j], minus[j] = 1e-5, -1e-5
            fd = (numeric_expected(table, plus) - numeric_expected(table, minus)) / 2e-5
            max_fd = max(max_fd, abs(fd - float(grad[j])))
        by_method = {m: moments(table, m) for m in methods}
        # Total covariance = full covariance + conditional component-selection covariance.
        fdist = list(distribution(table, 'Full_marginal'))
        extra = sum((p * norm2(g) for p, g in fdist), F(0))
        assert by_method['Sparse_marginal_HT']['trace_variance'] - by_method['Full_marginal']['trace_variance'] == extra
        rows.append({'task_id': task, 'reward_table': table, 'uniform_expected_reward': expected,
                     'exact_six_logit_gradient': grad, 'gradient_norm_squared': norm2(grad), 'methods': by_method,
                     'sparse_added_trace_from_component_selection': extra})
        guard()
    assert max_fd < 1e-8
    for constant in (0, 1):
        for m in methods:
            assert moments([[constant] * 3 for _ in range(3)], m)['trace_variance'] == 0
    grand = tuple(sum(row['exact_six_logit_gradient'][j] for row in rows) / 4 for j in range(6))
    between = sum((norm2(tuple(x - y for x, y in zip(row['exact_six_logit_gradient'], grand))) for row in rows), F(0)) / 4
    aggregate = {}
    for m, cost in methods.items():
        within = sum(row['methods'][m]['trace_variance'] for row in rows) / 4
        aggregate[m] = {'logical_pipeline_evaluations_per_estimator': cost,
          'fresh_Executor_requests_per_estimator_no_cache': cost * 2,
          'mean_conditional_trace': within, 'IID_shared_six_logit_total_trace': within + between,
          'conditional_trace_times_logical_cost': within * cost,
          'balanced_4_task_MSE_at_120_pipeline_budget': within * cost / 120,
          'IID_task_MSE_at_120_pipeline_budget': (within + between) * cost / 120,
          'balanced_draws_per_task_at_120': 30 // cost, 'IID_draws_at_120': 120 // cost}
    result = {'status': 'PASS_EXACT_SAVED_GRID_CREDIT_DIAGNOSTIC',
      'policy': 'Hypothetical independent uniform categorical(3)x categorical(3), six action logits; not measured neural Proposer probabilities',
      'baseline_definition': 'Full/Sparse use policy-marginal row/column baselines, not historical None-deletion LOO',
      'rows': rows, 'shared_six_logit_gradient': grand, 'between_task_gradient_trace': between, 'aggregate': aggregate,
      'maximum_central_finite_difference_error': max_fd, 'exact_rational_unbiasedness_all_methods': True,
      'exact_sparse_variance_decomposition': True, 'constant_reward_controls': True,
      'budget_is_hypothetical_fresh_no_cache_pipeline_count_not_new_acquisition': True,
      'actual_saved_source_cost': {'Executor_requests': 72, 'factual_pipelines': 36,
        'new_tokens': a['worker']['output_tokens'], 'wall_seconds': a['exit']['global_elapsed_seconds']},
      'new_model_loads': 0, 'new_reward_calls': 0, 'new_Executor_requests': 0, 'new_GPU_operations': 0,
      'new_parameter_gradients': 0, 'updates': 0, 'paid_API_calls': 0,
      'elapsed_seconds': time.monotonic() - START, 'peak_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    guard()
    save(out / 'RESULTS.json', result)
    files = [SOURCE / 'ANALYSIS.json', SOURCE / 'real_execution/flow/summary.json', Path(__file__)]
    save(out / 'SOURCE_MANIFEST.json', {'source_commit': '396a94ecf87268738249723a862aec051eac80fb',
      'sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}})
    text = ['# 保存网格的精确信用质量与逻辑预算诊断', '',
      '纯CPU有理数穷举，重用已完成的4题×9配置；新增模型、GPU、评分、更新、API均0。', '',
      '## 定义与边界', '',
      '假设两个独立三值动作均匀采样，对六个独立动作logit求梯度。它不是Qwen实际策略，',
      '也不是神经参数、AdamW更新、学习曲线或迁移效果。Full/Sparse在本分析使用策略边缘化',
      '反事实基线：固定另一组件，平均该组件三个动作的收益；不是历史None删除基线。', '',
      'Outcome为同题两个独立联合样本的G=2 RLOO平均；Full一次联合样本加完整行列；',
      'Sparse等概率选一个组件、乘2恢复无偏。三者对同一目标精确无偏，完整协方差保留。',
      'Full需要5个不同配置，Sparse需要3个，Outcome消耗2次逻辑pipeline评价（即使抽到重复配置也计费）。',
      '不缓存时每pipeline含draft+review两个Executor请求；本次只CPU查表，没有实际追加这些请求。', '',
      '## 结果', '',
      '|方法|平均条件方差trace|方差×逻辑评价数|平衡四题120评价预算MSE|IID题目120评价预算MSE|',
      '|---|---:|---:|---:|---:|']
    for m, v in aggregate.items():
        text.append(f"|{m}|{float(v['mean_conditional_trace']):.9f}|{float(v['conditional_trace_times_logical_cost']):.9f}|{float(v['balanced_4_task_MSE_at_120_pipeline_budget']):.9f}|{float(v['IID_task_MSE_at_120_pipeline_budget']):.9f}|")
    text += ['', 'MSE是相对于四题平均六logit梯度的平方L2误差期望。平衡设计每题30评价，',
      '分别允许Outcome15、Full6、Sparse10个独立估计器再平均；总计120pipeline/240Executor的假想预算。',
      'IID设计每个估计器先独立均匀抽题，另含题间梯度方差；二者不是历史神经训练的重放。', '',
      f'独立中心差分最大误差{max_fd:.3e}；全部无偏性和Sparse额外选择方差用Fraction精确验证。',
      '全1与全0题三种方法方差均0。仅有两道题提供非零动作梯度，不能把四题视为广泛能力证据。', '',
      '## 解释限制', '',
      '较小的单估计器方差不必抵消额外查询成本；等预算排序必须按表计算，不能默认组件更优。',
      '这些是固定策略、特定坐标和已测确定性网格上的结果；不支持S-CLOO实际训练效率、',
      '最优采样、神经共享参数干扰、不同题族或随机Executor的一般结论。',
      '所有36事实pipeline的原采集费72Executor/4475新token/567.303秒已经支付，不能将其当免费训练数据。',
      '共享上游draft缓存可能改变成本排序，但本表未使用缓存，也未测量该优化的实际费用。', '',
      '源记录、代码SHA与完整有理数均在SOURCE_MANIFEST.json/RESULTS.json；CPU限制120秒/128MiB。']
    (out / 'REPORT.md').write_text('\n'.join(text) + '\n')
    print(json.dumps({'status': result['status'], 'max_FD_error': max_fd, 'aggregate': encode(aggregate),
                      'elapsed_seconds': result['elapsed_seconds'], 'peak_RSS_KiB': result['peak_RSS_KiB']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=B / 'execution')
    main(parser.parse_args().out)
