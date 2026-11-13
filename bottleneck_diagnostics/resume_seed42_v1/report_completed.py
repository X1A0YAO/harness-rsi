"""Summarize audited saved results; no model or training operations."""
import hashlib
import json
import os
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
RUN=ROOT/'bottleneck_diagnostics/runs/bottleneck_resume_seed42_v1_20261113'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

audit=read(BASE/'analysis/AUDIT.json')
assert audit['status']=='PASS' and audit['total_updates']==98
auth=read(BASE/'AUTHORIZATION.json')
assert all(sha(ROOT/p)==h for p,h in auth['source_sha256'].items())
assert all(sha(ROOT/p)==h for p,h in read(ROOT/'bottleneck_diagnostics/FAILURE_AUDIT.json')['input_sha256'].items())
assert all(sha(ROOT/p)==h for p,h in read(ROOT/'bottleneck_diagnostics/resource_load_v1/attempt3/AUDIT.json')['input_sha256'].items())
summary=read(BASE/'execution/summary.json')
assert summary['status']=='PASS_COMPLETE_98_UPDATES'
assert summary['elapsed_seconds']<1800
assert not summary['supervisor']['cleanup']['owned_group_present_after_cleanup']
try: os.killpg(summary['supervisor']['pgid'],0)
except ProcessLookupError: pass
else: raise AssertionError('Owned process group still exists; investigate identity')
telemetry=lines(BASE/'execution/host_telemetry.jsonl')
minimum=min(r['headroom_gib'] for r in telemetry)
events=read(BASE/'execution/windows_event2004.json')
head=read(BASE/'execution/admission.json')['snapshot']['headroom_gib']
arms=audit['arms']
resource={'status':'PASS_RESOURCE_AND_PRESERVATION_AUDIT','original_failed_run_unchanged':True,
          'previous_successful_load_records_unchanged':True,'frozen_resume_sources_unchanged':True,
          'process_group_absent':True,'sample_count':len(telemetry),'sampled_min_headroom_gib':minimum,
          'preflight_headroom_gib':head,'elapsed_seconds':summary['elapsed_seconds'],
          'windows_event_query':events,'source_sha256':sha(Path(__file__))}
with (BASE/'RESOURCE_AUDIT.json').open('x') as f: json.dump(resource,f,indent=2)
text=['# 恢复的小规模正对照诊断：seed 42','',
      '**实现与执行检查通过：98/98 次更新完成。科学正对照是否达到标准，见下表；没有扩大规模。**','',
      '本次依据用户新的明确授权，在独立目录运行。保留原失败记录、全部历史实验与权重。使用同一 Qwen3-1.7B、4-bit NF4/BF16、LoRA r=8/alpha=16/q_proj/v_proj、AdamW lr=1e-5、全局梯度范数上限 1；每步八个可微前向后一次联合 backward/step。没有 PPO Clip、KL、梯度累积、额外 seed、付费 API 或真实 Harness。模型只加载一次。','',
      '运行顺序：CE gate 1 → CE main 48 → EXACT-J gate 1 → EXACT-J main 48。四阶段均从逐张量恢复并验证哈希相同的初始 LoRA 开始，每阶段使用新 AdamW。gate 的更新不会带入 main。','',
      f'新鲜准入提交余量 **{head:.4f} GiB**；{len(telemetry)} 次宿主机采样中最低 **{minimum:.4f} GiB**。监督器总用时 **{summary["elapsed_seconds"]:.2f} 秒**，低于 1800 秒。准入线 12 GiB、运行停止线 2 GiB。进程 exit 0，进程组已退出。event 2004 查询状态 `{events["status"]}`，事件数 `{events["event_count"]}`。这些是采样值，不排除采样间瞬时波动。','',
      '## 结果','',
      '预先规定的科学成功标准：同一监测点全部八个正确动作概率 ≥0.80，且四状态平均精确 J≥0.58。实施 gate 通过仅代表前向、解析梯度、反向、优化器和保存检查通过，不要求一步达到科学成功标准。','',
      '| 阶段 | 更新 | 最终 J | ΔJ | 最低正确概率 | 平均熵 bits | 首次达标主更新 |',
      '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
for name in ('CE_gate','CE_main','EXACT_J_gate','EXACT_J_main'):
    a=arms[name]; f=a['final']
    text.append(f'| {name} | {a["updates"]} | {f["J"]:.9f} | {a["delta_J"]:+.9f} | {f["min_correct_probability"]:.6f} | {f["mean_entropy_bits"]:.6f} | {a["first_positive_control_checkpoint"] if a["first_positive_control_checkpoint"] is not None else "未达到"} |')
text += ['', '初始 J=0.07467462021197377，初始平均熵=0.9535941184681548 bits。每四次主更新监测，首次达标仅指记录的检查点，不能定位两个检查点之间的首次跨越。','',
         '| 状态 | CE48 q0 | CE48 q1 | Exact-J48 q0 | Exact-J48 q1 |','| --- | ---: | ---: | ---: | ---: |']
for a,b in zip(arms['CE_main']['final']['states'],arms['EXACT_J_main']['final']['states']):
    text.append(f'| {tuple(a["state"])} | {a["q0"]:.6f} | {a["q1"]:.6f} | {b["q0"]:.6f} | {b["q1"]:.6f} |')
text += ['', '| 主实验 | D0 / D1（条件区分度） | 正确概率改善对数 | 范数裁剪步数 | 峰值 allocated / reserved GiB |',
         '| --- | --- | ---: | ---: | --- |']
for name in ('CE_main','EXACT_J_main'):
    a=arms[name]; d=a['final']['discrimination']
    text.append(f'| {name} | {d[0]:.6f} / {d[1]:.6f} | {a["improved_correct_pairs"]}/8 | {a["norm_clipped_updates"]}/48 | {a["peak_allocated_bytes"]/1024**3:.4f} / {a["peak_reserved_bytes"]/1024**3:.4f} |')
text += ['', 'D0/D1 是期望正确标签为 1 与 0 两组状态的平均输出 1 概率差；共同偏好某个输出不等于学会状态规则。显存是 PyTorch 分配器峰值，不是整卡所有进程占用。','',
         '![学习曲线](analysis/learning_curves.png)','', '![正确动作概率](analysis/correct_probabilities.png)','',
         '## 核验与预算','',
         f'独立只读审计重新计算了每个监测点的精确期望收益、概率、熵、区分度、成功条件和全部计数。四阶段总计 {audit["totals"]["optimization_forward_pairs"]} 个优化前向、{audit["totals"]["monitor_forward_pairs"]} 个监测前向（合计 1024）、98 次联合模型 backward/optimizer step，另有 98 次 logit-only 解析梯度校验；480 次 CPU 监测 reward 枚举。输入 token 计数见 AUDIT.json。',
         f'全部实时 logit 梯度最大误差为 {max(a["max_live_logit_gradient_error"] for a in arms.values()):.6g}，通过 5e-7 门槛。没有 NaN/Inf 或 CUDA/OOM 失败。CPU 复核为 10 个表、320 个有限差分坐标，最大误差 2.8391e-11。',
         '', '标签监督和精确收益均使用额外 oracle 信息，训练 evaluator 条件成本为 null（不可套用），不能把它们视为零成本算法，也不能与既有 192/384/576 条件预算直接比较。原始代码、旧失败结果及上一单次加载记录哈希未改变。',
         '', 'SDPA backward 使用 deterministic warn_only，不能承诺位级训练复现；保存了配置、初始哈希、完整步骤和曲线、四个阶段 adapter。原 worker 日志保留所有警告。',
         '', '## 研究解释','']
passes=[n for n in ('CE_main','EXACT_J_main') if arms[n]['first_positive_control_checkpoint'] is not None]
text.append('达到预先规定成功标准的主实验：'+('、'.join(passes) if passes else '无')+'。')
text.append('本次监督 CE 的八个正确动作概率全部提高，最终八个贪心动作也全部正确；但最低概率仅 0.5304，因此贪心满分会夸大策略的确定程度。CE 的精确 J 从 0.07467 提高到 0.27933，支持本任务上确有改善，尚不满足预先规定的高置信拟合标准。')
text.append('Exact-J 的平均收益提高更多（最终 0.32075），但仅 5/8 个正确概率改善。组件 0 在状态 (0,1)、(1,0) 的正确概率分别降到 0.26497、0.22323，组件 1 在 (1,0) 降到 0.41181；(1,0) 的期望收益降到 -0.23249。平均熵下降到 0.67263 bits 也包含对错误动作更有把握，不能将熵下降一概视为学习成功。CE 与 Exact-J 的组件 0 条件区分度分别为 0.14640 与 0.08439；平均收益较高并不代表 XOR 组件学得更好。')
text.append('两个 gate 的第一步 J 均略降，随后主实验总体改善；解析梯度校验通过并不保证 AdamW 的每个有限步都单调提高 J，尤其 CE 的优化目标本身不同。主实验 CE 与 Exact-J 分别有 39/48、34/48 步触发参数梯度范数裁剪。这是 norm clipping，不是 PPO ratio clipping；这些数据不能单独证明梯度裁剪导致失败。')
text.append('Exact-J 已排除动作采样与信用估计的 Monte Carlo 方差，却仍出现状态间不均衡，因而本次结果不支持把一切问题简单归为采样方差。CE 在相同模型与步数下改善全部八项，也不支持“模型完全不能区分状态”的说法。有限训练步数、共享参数下的优化路径和目标函数差异仍是待区分因素，本轮未做对应消融。数学上，正确动作的 logit 梯度绝对值为 CE 的 (1-q)/8 与 Exact-J 的 (0.7+0.25*q_other)*q*(1-q)/4；Exact-J 对低 q 项存在额外的 q 因子。这是目标的性质，尚不能据此次单 seed 结果认定它是唯一原因。')
text.append('本实验区分可复现执行与有限预算拟合成功。达到标准可以支持该接口在额外信息下的有限预算可表达性；未达到标准只说明本模型/接口/LoRA/优化器/48步预算组合未满足阈值，不能据此断言模型能力不足。Exact-J 消除了动作采样的 Monte Carlo 噪声，但仍存在参数共享、目标函数尺度和优化路径差异；本实验不能唯一归因此前 RL 结果。')
text.append('这不是 S-CLOO 学习效率比较，不提供迁移、真实 Harness 或多种子显著性证据。建议 **MODIFY：先审核本报告，再确定针对已观察瓶颈的下一项有限诊断**；本轮到此结束，不自动加步数、改学习率或运行新种子。')
text += ['', '## 文件','',
         '- [完整分析审计及权重哈希](analysis/AUDIT.json)、[资源和历史保留审计](RESOURCE_AUDIT.json)。',
         '- [监督器总结](execution/summary.json)、[完整 worker 日志](execution/worker.log)、[宿主机采样](execution/host_telemetry.jsonl)。',
         '- [新授权](AUTHORIZATION.json)、[实现说明](EXECUTION_NOTE.md)、[对原 runtime 的完整差异](runtime.diff)。',
         '- 新训练输出：`bottleneck_diagnostics/runs/bottleneck_resume_seed42_v1_20261113`。四个 adapter 保留本地，SHA-256 见分析审计；按项目既有规则不上传模型权重。日志、配置、报告和图上传 GitHub。','']
with (BASE/'REPORT.md').open('x') as f: f.write('\n'.join(text))
print(json.dumps({'resource':resource,'main':{n:{'J':arms[n]['final']['J'],'min_q':arms[n]['final']['min_correct_probability'],'first_success':arms[n]['first_positive_control_checkpoint']} for n in ('CE_main','EXACT_J_main')}},indent=2))
