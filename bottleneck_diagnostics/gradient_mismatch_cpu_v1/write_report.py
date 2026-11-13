import json
from pathlib import Path
BASE=Path(__file__).resolve().parent
r=json.loads((BASE/'RESULTS.json').read_text())
assert (BASE/'corrected.exit_code').read_text().strip()=='0'
assert r['status']=='PASS_CPU_SAVED_ARRAY_DECOMPOSITION' and not r['cuda_initialized']
a,b=r['checkpoints']['0'],r['checkpoints']['16']
text=['# 已保存梯度的 CPU 误差定位','',
      '**只读分析完成；0次模型加载、前向、反向、优化器更新或新增历史映射。原六小时实验保持停止。**','',
      '所有旧工件先核对停止审计中的SHA-256，再用CPU加载t=0和t=16已有数组。没有重新求梯度，没有改变原5%门槛。首版CPU审计的dtype比较错误和shell退出码记录错误已保留，修正过程见 [AUDIT_CORRECTION.md](AUDIT_CORRECTION.md)；修正后的脚本退出0。','',
      '| 量 | t=0 | t=16 |','| --- | ---: | ---: |']
for label,key in [('原dtype相对L2','original_dtype_gate_relative_l2'),('float64复算相对L2','relative_l2'),
                  ('联合梯度范数','raw_norm'),('绝对误差范数','error_norm'),
                  ('各加权项范数之和','sum_weighted_pair_norms'),
                  ('抵消比：各项范数之和/重建总梯度范数','cancellation_ratio_sum_norms_over_reconstructed_norm'),
                  ('误差/各项范数之和','error_over_sum_weighted_pair_norms'),
                  ('最优全局缩放后残差/联合梯度范数','residual_relative_l2_after_best_rescaling'),
                  ('仅CPU线性求和float32与float64差/联合梯度范数','float32_vs_float64_saved_linear_sum_relative_error')]:
    text.append(f'| {label} | {a[key]:.9g} | {b[key]:.9g} |')
text += ['', '## 证据如何改变下一步','',
 '1. 原5%门槛的失败复现：保留原dtype计算时，t=16仍为6.038511%。float64复算约6.038250%，仍然超限。审计dtype修正不构成推翻原停止决定的理由。',
 '2. 误差的绝对范数由0.059866到0.060322，变化很小；联合梯度范数由1.312224到0.998996下降。相对误差增长不能单独当成底层计算“越来越不准”的证据。',
 '3. 抵消比由11.18增至14.09。相对各项范数之和，误差仅约0.405%与0.429%；不同项抵消后，误差相对净梯度被放大。这是向量算术分解，不是单项反向误差已被测出的估计，也不证明任何一个内核的根因。',
 '4. 全局最优缩放后，t=16仍有约6.038%的残差；问题并非一个共同倍率即可解释。CPU float32/float64线性求和差仅约2.11e-7，远小于0.06038，所以“已存数组在CPU求和的舍入误差”不足以单独解释失配。',
 '', '## 参数组定位','',
 '| 参数组 | t=0误差能量份额 | t=16误差能量份额 | t=16组内相对L2 |','| --- | ---: | ---: | ---: |']
for name in a['groups']:
    text.append(f'| {name} | {a["groups"][name]["error_energy_share"]:.6%} | {b["groups"][name]["error_energy_share"]:.6%} | {b["groups"][name]["relative_l2"]:.6%} |')
text += ['', 't=16误差能量约99.943%集中在LoRA B，v_proj B约75.240%。t=0的LoRA A真实梯度与误差均为0，符合初始B=0时的乘积结构；不据此把t=0组内0/0解释为高精度证明。逐参数完整表见RESULTS.json。','',
         't=16贡献最大的五个张量：','', '| 参数 | 误差能量份额 |','| --- | ---: |']
for p in b['parameters'][:5]:text.append(f'| `{p["name"]}` | {p["error_energy_share"]:.4%} |')
text += ['', '## 不能从现有数据识别的部分','',
 '现有数组没有同一输出反向seed的重复梯度、权重在backward前后施加的对照、或不同精度/attention kernel的对照。数学上，在精确算术下，先对margin求导再线性加权，应与在同一图上反向加权loss一致；浮点反向本身不必严格线性。这里的差异可能涉及反向缩放顺序、低精度计算路径、非严格确定性或实现细节，但当前保存数组不能区分这些候选。',
 '这些数值失配不是S-CLOO的动作采样方差，也不是对“Full-LOO方差更低”的否证；它们限制的是当前逐项Jacobian对真实训练梯度及AdamW方向的可靠解释。不能用高余弦替代逐项响应稳健性。',
 '', '## 建议','',
 '下一步宜做固定t=16、不更新参数的“反向前加权 vs 反向后加权”路径诊断，先检验数值解释工具，再考虑恢复较长机制实验。待审核协议见 [PATH_REVIEW.md](PATH_REVIEW.md)。该协议尚未实现或执行；本轮没有自动恢复任何模型操作。','']
with (BASE/'REPORT.md').open('x') as f:f.write('\n'.join(text))
print('Saved CPU decomposition report')
