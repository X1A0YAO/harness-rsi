"""Pure postprocessing of saved read-only inference and original training logs."""
import collections
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "artifacts"
TARGET = ROOT / "round1_results/DIAGNOSTIC_REPORT.md"
if TARGET.exists():
    raise RuntimeError("Refusing to overwrite an existing diagnostic report")
d = json.loads((OUT/"inference.json").read_text())
logs = json.loads((OUT/"log_analysis.json").read_text())
integrity = json.loads((OUT/"readonly_integrity.json").read_text())
assert integrity["unchanged"]
policies = d["policies"]
base = policies[0]
main = [p for p in policies if p["name"] in ("outcome_24","scloo_24","outcome_48_budget_matched")]
manifest = json.loads((ROOT/"round1_results/attempt_20261112_b/run_manifest.json").read_text())
by_key = {(p["seed"],p["name"]):p for p in main}
by_run = {(r["seed"],r["name"]):r for r in manifest}
paired = []
prefix_checks = []
state_tables = []
for seed in (42,43,44):
    o,s,b = [by_key[seed,name] for name in ("outcome_24","scloo_24","outcome_48_budget_matched")]
    paired.append({"seed":seed,"initial_J":base["mean_expected_reward"],
        "outcome24_J":o["mean_expected_reward"],"scloo24_J":s["mean_expected_reward"],
        "outcome48_J":b["mean_expected_reward"],
        "scloo_minus_outcome24":s["mean_expected_reward"]-o["mean_expected_reward"],
        "scloo_minus_outcome48":s["mean_expected_reward"]-b["mean_expected_reward"],
        "outcome48_minus_outcome24":b["mean_expected_reward"]-o["mean_expected_reward"]})
    trajectories = {}
    for name in ("outcome_24","scloo_24","outcome_48_budget_matched"):
        run = by_run[seed,name]
        trajectories[name] = [json.loads(line) for line in (ROOT/run["output"]/"metrics.jsonl").read_text().splitlines()]
    a,b = trajectories["outcome_24"],trajectories["outcome_48_budget_matched"]
    prefix_checks.append({"seed":seed,
        "state_matches":all(x["state"]==y["state"] for x,y in zip(a,b)),
        "bundle_matches":sum(x["bundles"]==y["bundles"] for x,y in zip(a,b)),
        "returns_matches":sum(x["returns"]==y["returns"] for x,y in zip(a,b)),
        "loss_max_abs_diff":max(abs(x["loss"]-y["loss"]) for x,y in zip(a,b)),
        "gradient_norm_max_abs_diff":max(abs(x["gradient_norm_before_clip"]-y["gradient_norm_before_clip"]) for x,y in zip(a,b))})
    assert all(x["state"]==y["state"] for x,y in zip(a,trajectories["scloo_24"]))
    for name in ("outcome_24","outcome_48_budget_matched"):
        t = trajectories[name]
        counts = collections.Counter(tuple(r["state"]) for r in t)
        state_tables.append({"seed":seed,"updates":len(t),"state_counts":[counts[state] for state in ((0,0),(0,1),(1,0),(1,1))],
            "target1_fraction":[sum((r["state"][0]^r["state"][1]) if j==0 else 1-r["state"][1] for r in t)/len(t) for j in (0,1)]})
(OUT/"paired_results.json").write_text(json.dumps(paired,indent=2))
(OUT/"outcome_prefix_checks.json").write_text(json.dumps(prefix_checks,indent=2))
(OUT/"state_sampling.json").write_text(json.dumps(state_tables,indent=2))
with (OUT/"paired_results.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(paired[0])); writer.writeheader(); writer.writerows(paired)
with (OUT/"enumerated_action_combinations.csv").open("w",newline="") as f:
    writer=csv.writer(f);writer.writerow(["policy","x","y","action0","action1","probability","reward","expected_contribution"])
    for p in policies:
        for row in p["states"]:
            for cell in row["combinations"]:
                writer.writerow([p["label"],*row["state"],*cell["actions"],cell["probability"],cell["reward"],cell["probability"]*cell["reward"]])
with (OUT/"policy_summary.csv").open("w",newline="") as f:
    writer=csv.writer(f);writer.writerow(["policy","seed","arm","J","delta_J","greedy","q0","q1","H0_bits","H1_bits"])
    for p in policies:
        writer.writerow([p["label"],p["seed"],p["name"],p["mean_expected_reward"],p["mean_expected_reward"]-base["mean_expected_reward"],p["mean_greedy_reward"],*p["mean_correct_probability"],*p["mean_entropy_bits"]])

means = {name:statistics.mean(p["mean_expected_reward"] for p in main if p["name"]==name) for name in ("outcome_24","scloo_24","outcome_48_budget_matched")}
roundoff = max(abs(c["probabilities"][i]-c["sampling_softmax_fp32"][i]) for p in policies for row in p["states"] for c in row["components"] for i in (0,1))
replays = sum(p.get("greedy_replay_matches",False) for p in policies[1:])
L = ["# Harness-RSI 第一轮只读结果诊断", "",
    f"生成时间：{datetime.now().astimezone().isoformat()}。本次只读取原模型、11 个已保存 adapter 与原日志，新增诊断输出；没有优化器、反向传播、参数更新、reward/训练配置改动、模型下载、付费 API 或第二轮训练。", "",
    "## 结论先行", "",
    f"1. **有条件地学到了更好的策略：outcome-48 的三个 seed 均提升了精确策略期望收益。** 初始 J={base['mean_expected_reward']:.6f}，outcome-48 均值 {means['outcome_48_budget_matched']:.6f}，平均增加 {means['outcome_48_budget_matched']-base['mean_expected_reward']:.6f}。这里的“更好”只指四状态均匀分布、受限 0/1 动作空间下的采样收益，不代表学会真实 Harness 改进或规则本身。",
    f"2. **本轮 S-CLOO 未提高学习效率。** S-CLOO-24 的 J 均值 {means['scloo_24']:.6f}，相同 192 次训练 evaluator 条件的 outcome-48 为 {means['outcome_48_budget_matched']:.6f}；三个配对 seed 全部较低。同为 24 次更新时，S-CLOO 对 outcome-only 仅 1/3 个 seed 更好，并花两倍 evaluator 条件。不能将这三个 seed 外推为算法普遍劣势或统计等价结论。",
    "3. **贪心评价确实掩盖/反转了部分改进，但不能解释 S-CLOO 的全部问题。** outcome-48 / seed43 的贪心奖励降至 0，J 却由 0.074675 升至 0.098906；S-CLOO / seed44 的贪心奖励仍为 0.0625，J 却降至 0.044660。S-CLOO 的两个 seed 出现真实期望收益下降。",
    "4. **可确认的失败模式是概率偏向和部分错误自信；主因尚不能唯一识别。** 24→48 步的 outcome 配对结果支持当前训练预算有影响；日志显示频繁梯度裁剪及少量状态样本偏斜。真实梯度方差、实际参数步长、能力上界均缺少识别数据，不能把效果归因于这些未测变量。", "",
    "## 方法、完整性与数值边界", "",
    f"固定原 revision `{d['revision']}`，沿用第一轮 NF4 double quant、BF16、SDPA、同一提示词、thinking=False、独立组件和 token IDs 15/16。仅调用原脚本 init_model/choice_logits/reward 等函数进行加载与只读计算，未调用 train/main；所有前向均 eval + no_grad，所有参数 requires_grad=False，未合并或保存模型。一次加载冻结基座，逐个读取并切换 adapter。",
    f"初始 adapter 没有历史快照，按原 seed42 及初始化函数重建零 LoRA-B；其完整 adapter 初始哈希与原记录匹配：{d['initial_adapter_hash_matches_seed42']}。零 B 下应与基座等价，禁用 adapter 对照最大 logit 差 {d['baseline_vs_disabled_max_logit_diff']:.1g}；全部 adapter 推理后切回初始策略，最大 logit 差 {d['initial_end_max_logit_diff']:.1g}。不同 seed 的初始 LoRA-A 不同，但 B 为零、基座冻结，初始策略等价。本次初始概率是同配置重建值，不冒充当时未记录的历史概率。",
    f"11 个 adapter 的贪心奖励重放匹配原记录 {replays}/11。{integrity['input_files']} 个输入文件（包含模型分片、adapter、原运行日志/JSON、原报告与代码）前后 SHA256 不变；清单见 artifacts/inputs_before.json、readonly_integrity.json。两个原权重分片哈希也纳入校验。未改写第一轮 REPORT.md。",
    f"“精确”指对离散动作的四种组合求和，不是 Monte Carlo 估计。神经网络仍是 NF4/BF16 数值前向；用得到的两个 logits 作 float64 softmax，再用 float64 枚举。与原 float32 sampling softmax 的最大概率差为 {roundoff:.3e}。训练期 SDPA backward 非确定性警告仍是历史限制；本次初始前后读出一致并不能保证未来训练位级复现。", "",
    "组件 0=PROMPT，正确动作 x XOR y；组件 1=RECOVERY，正确动作 1-y。定义 q_j(s)=该组件正确动作概率，p_j(a|s) 是在 0/1 两 token 间归一化的策略，**不是整个词表上的 token 概率**。状态均匀加权；八次旧监控只是四状态各重复两次。", "",
    "```text", "pi(a0,a1|s) = p0(a0|s) p1(a1|s)",
    "E[R|s] = sum_{a0,a1 in {0,1}} pi(a0,a1|s) R(s,a0,a1)",
    "       = 0.7(q0+q1) - 0.7 + 0.25 q0 q1",
    "J = (1/4) sum_s E[R|s]",
    "H_j(s) = -sum_a p_j(a|s) log2 p_j(a|s); H_joint=H0+H1", "```", "",
    "独立策略使乘积分布可用。熵单位 bits，单组件上限 1；熵降低只有结合正确概率方向才有意义。均匀随机策略 J=0.0625，理想全正确策略 J=0.95。每个状态的枚举与上述闭式交叉检查误差 <1e-12。", "",
    "| 状态 | 正确动作 | R(00) | R(01) | R(10) | R(11) |", "|---|---|---:|---:|---:|---:|",
    "| 00 | 01 | 0 | .95 | -.70 | 0 |", "| 01 | 10 | 0 | -.70 | .95 | 0 |",
    "| 10 | 11 | -.70 | 0 | 0 | .95 |", "| 11 | 00 | .95 | 0 | 0 | -.70 |", "",
    "全部 12 个策略 × 四状态 × 四动作组合的概率、reward 和贡献保存于 artifacts/enumerated_action_combinations.csv（192 行）；完整概率和 logits 另见 artifacts/inference.json。", "",
    "## 全部模型的平均期望收益、正确概率与熵", "",
    "下表均对四状态等权平均；两个四步 smoke 仅作附录式诊断，不混入三种子主对照均值。H0/H1 是每组件平均熵，q0/q1 是平均正确动作概率。", "",
    "| 策略 | seed | J | ΔJ 初始 | 贪心奖励 | q0 | q1 | H0 bits | H1 bits |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for p in policies:
    L.append(f"| {p['name']} | {p['seed'] if p['seed'] is not None else '—'} | {p['mean_expected_reward']:.6f} | {p['mean_expected_reward']-base['mean_expected_reward']:+.6f} | {p['mean_greedy_reward']:.4f} | {p['mean_correct_probability'][0]:.6f} | {p['mean_correct_probability'][1]:.6f} | {p['mean_entropy_bits'][0]:.6f} | {p['mean_entropy_bits'][1]:.6f} |")
L += ["", "## 各 seed 配对及学习效率", "",
    "| seed | 初始 J | outcome24 J | S-CLOO24 J | outcome48 J | SC−out24 | SC−out48 | out48−out24 |",
    "|---:|---:|---:|---:|---:|---:|---:|---:|"]
for row in paired:
    L.append("| " + str(row["seed"]) + " | " + " | ".join(f"{row[k]:+.6f}" for k in list(row)[1:]) + " |")
L += ["", "| 实验臂 | J mean ± 样本SD | ΔJ mean | ΔJ/100 条件 | ΔJ/100 更新 | ΔJ/更新墙钟秒 |",
    "|---|---:|---:|---:|---:|---:|"]
for name in ("outcome_24","scloo_24","outcome_48_budget_matched"):
    group=[p for p in main if p["name"]==name]
    vals=[p["mean_expected_reward"] for p in group]
    L.append(f"| {name} | {statistics.mean(vals):.6f} ± {statistics.stdev(vals):.6f} | {statistics.mean(p['delta_expected_reward'] for p in group):+.6f} | {statistics.mean(100*p['delta_expected_reward']/p['training_conditions'] for p in group):+.6f} | {statistics.mean(100*p['delta_expected_reward']/p['updates'] for p in group):+.6f} | {statistics.mean(p['delta_expected_reward']/p['training_update_wall_seconds'] for p in group):+.7f} |")
L += ["", "效率比只是固定起终点的描述性收益/资源，不是学习曲线斜率；负值表示该资源预算下退步，不能把更多非零梯度计作效率提高。这里的条件数是 synthetic reward 调用，不是 API 成本。更新墙钟来自原日志（采样、反向及 CUDA synchronize），不等于纯 GPU kernel 时间。outcome24/SC24 更新数相同，条件数 96/192；SC24/outcome48 条件数同为 192，更新数和遇到的状态组数 24/48。不能称为完全计算量匹配。", "",
    "outcome24 与 outcome48 的前 24 步状态、bundle、return、loss 在三个 seed 的日志中逐项一致（每个 seed 24/24，最大 loss 差 0），核对结果见 artifacts/outcome_prefix_checks.json；未保存当时的参数快照，不能验证逐步权重字节相同。outcome48 的 J 在三个 seed 均高于 outcome24，支持**该 outcome 协议在 48 步时优于 24 步**。S-CLOO 没有 48 步对照，不能推断给它更多步数一定改善。", "",
    "贪心奖励的两个典型误导：seed43 outcome48 的 J 增加 0.024231，贪心却从 0.0625 降到 0；seed44 outcome24 的 J 小幅增加 0.000422，贪心却降至 -0.175。反过来，seed44 S-CLOO 贪心保持 0.0625，J 实际减少 0.030014。需要期望收益来识别这些概率变化；但在精确 J 下 S-CLOO 的同预算劣势仍存在，不能全归咎于指标。", "",
    "## 熵、组件与状态层面的失败模式", "",
    "- 初始 PROMPT 平均正确概率 0.492551、熵 0.996955：在此受限读出下接近随机；RECOVERY 正确概率 0.523756、熵 0.910233。outcome48 的 PROMPT 平均正确概率三个 seed 都超过 0.5，但仅约 0.505–0.511，仍远未掌握 XOR 规则。",
    "- seed42 S-CLOO：PROMPT/RECOVERY 熵由 0.996955/0.910233 降到 0.944419/0.491298；RECOVERY 平均正确概率从 0.523756 降到 0.491730。它对四状态均偏向 RECOVERY 动作 1（概率约 0.780–0.963），而 y=1 应选择 0；在 01/11 的正确概率降到 0.0645/0.1594。更低熵不是学对。",
    "- seed44 S-CLOO：PROMPT 对四状态均偏向动作 1，RECOVERY 也均偏向 1；熵分别降到 0.913697/0.615431。状态 11 的期望收益相对初始减少 0.33883，尽管状态 10 增加 0.30620，均值最终仍下降。",
    "- seed43 S-CLOO：RECOVERY 平均正确概率上升，但 PROMPT 下降；其净 J 只增加 0.002475，熵的变化同样不能代替正确概率。", "",
    "以下列出每个策略的四状态结果，完整精度见 artifacts/state_component_probabilities.csv。q0/q1 为选对概率；不是原始 p(action=1)。", "",
    "| 策略 | seed | 状态 | q0 | q1 | H0 bits | H1 bits | 精确 E[R|s] |",
    "|---|---:|---|---:|---:|---:|---:|---:|"]
for p in policies:
    for row in p["states"]:
        a,b=row["components"]
        L.append(f"| {p['name']} | {p['seed'] if p['seed'] is not None else '—'} | {row['state'][0]}{row['state'][1]} | {a['correct_probability']:.6f} | {b['correct_probability']:.6f} | {a['entropy_bits']:.6f} | {b['entropy_bits']:.6f} | {row['expected_reward']:.6f} |")
L += ["", "## Advantage 分布、梯度与尺度", "",
    "已从原 state/bundle/return 重新计算全部 11 次运行的 reward 与 advantage，与日志一致。outcome 每组四个 advantage 用两组件共同广播，因此总共八个 component coefficient 中有重复，不能当作八个独立样本；S-CLOO 每个 bundle 只有一个组件非零，八个 coefficient 恰有四个结构性零。表中全项 RMS 包含这些零，active RMS 仅取非零项，不能只凭二者之一下方差结论。", "",
    "| 实验臂 | seed | 全项均值 | 全项RMS | active RMS | 零项% | 裁剪前norm均值±SD | norm>1 % | 推算clip系数中位数 | 零grad步/零return-var组 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
for row in logs:
    a=row["all_component_coefficients"];g=row["gradient_norm_preclip"]
    L.append(f"| {row['name']} | {row['seed']} | {a['mean']:+.4f} | {a['rms']:.4f} | {row['nonzero_coefficients']['rms']:.4f} | {100*a['zero_fraction']:.1f} | {g['mean']:.3f} ± {g['std_population']:.3f} | {100*row['clip_fraction']:.1f} | {row['inferred_clip_scale']['median']:.4f} | {row['zero_gradient_steps']}/{row['zero_return_variance_groups']} |")
L += ["", "- outcome 非零方差组的 group-normalized advantage 均值约 0、RMS 约 1；零方差组全部为 0。S-CLOO 非零系数仅 {-0.7,+0.7,+1.2}，加上非选中组件的零项，均值不必为 0，也未作 group 标准化。不同目标/稀疏分配下的 raw loss 不能直接横比。",
    "- S-CLOO 三个 24 步运行均 24/24 有非零梯度；outcome24 分别 23/24、23/24、21/24。S-CLOO 在 return 零方差组仍可有 component credit，说明信号并未整体消失；更多非零梯度没有转化为更高 J。第一轮已核验所有运行的 56 个 LoRA-B 矩阵发生更新，不能把效果不佳解释成完全没训练。",
    "- S-CLOO 的所有更新 norm>1；outcome 几乎所有非零梯度也 norm>1。代码按 max_norm/(norm+1e-6) 全局裁剪，表中 clip 系数由日志推算，非新增实测参数步长。两方法的 active 梯度在进入 AdamW 前长度大多已接近 1；仅把系数 RMS 或裁剪前 norm 变大/变小，不能直接等同为参数步长变化。AdamW 动量、逐参数预条件和 weight decay 进一步影响实际更新。零梯度也不必等于参数不动。",
    "- **缺失：逐参数梯度向量、梯度方向/协方差、同一固定 state/参数下重复估计、AdamW 状态与逐步参数差。** 所以不能计算真实梯度估计方差、SNR、方向冲突或实际参数步长，不能认定“主要因为 S-CLOO 梯度方差大/小”。表中 norm 的跨步 SD 只是不同 state/策略时的标量波动。",
    "- 理论上，在固定 bundle 的两组件梯度贡献 g0/g1 已知时，均匀抽一个组件的 2g_J 相对 g0+g1 引入条件协方差 (g0-g1)(g0-g1)^T；本轮未记录这些向量，无法数值评估，也不能据此比较已标准化 outcome 的总方差。", "",
    "## 训练样本分布与归因边界", "",
    "24 步两方法的 state 序列相同。48 步增加更新，也增加 state 组并改变有限样本比例；不是只改变梯度次数、其余完全固定。表中频率是训练 state 的目标标签，不是模型实际采样动作。", "",
    "| seed | 更新 | n00/n01/n10/n11 | PROMPT目标1占比 | RECOVERY目标1占比 |",
    "|---:|---:|---|---:|---:|"]
for row in state_tables:
    L.append(f"| {row['seed']} | {row['updates']} | {'/'.join(map(str,row['state_counts']))} | {row['target1_fraction'][0]:.4f} | {row['target1_fraction'][1]:.4f} |")
L += ["", "seed42 前 24 组只有 1 组状态 01，RECOVERY 目标1占 19/24；其固定动作1偏向与这一经验比例同向，是一个有日志支持的关联。seed44 的 RECOVERY 目标1比例却低于一半，S-CLOO 仍偏向1，因此**样本失衡不能单独解释所有 seed**，也未通过受控干预证明是主因。", "",
    "| 候选解释 | 本轮支持什么 | 本轮不能确认什么 |",
    "|---|---|---|",
    "| 评价指标 | 贪心阈值确实掩盖连续概率改进，已由同一 adapter 的精确 J 证实 | 不能用指标问题解释 S-CLOO 两 seed 的真实 J 下降 |",
    "| 训练预算/步数 | outcome48 对 outcome24 的 J 三个配对均提高，前24步可观测日志一致 | 无 SC48、无中间 J/adapter，不能推断 SC 继续训就好；步数与新增样本共同变化 |",
    "| 信号尺度/梯度方差 | advantage 归一化/稀疏性不同，裁剪频繁，系数分布可核验 | 缺向量梯度与参数步长，不能确定真实方差/SNR及其因果作用 |",
    "| 模型能力 | 当前接口的初始 PROMPT 正确概率近随机，48步后改善仍很小，尚未学会条件规则 | 没有能力上界、监督学习或其他模型对照，不能判定1.7B表达能力不足 |",
    "| 状态分布/偏向 | 精确可见状态权重偏斜、固定动作偏向、错误自信 | 相关不等于原因；seed44不符合单一标签频率解释 |", "",
    "**总体判断：评价指标不充分是已证实的问题，outcome-only 在 48 步出现真实但很有限的策略改善；S-CLOO 当前未提高学习效率，且表现出较强错误自信/固定动作偏向。不能在现有证据下把剩余问题唯一归因于梯度方差、步数或模型大小。** 本次不调整任何设置、不追加训练或新实验来验证这些解释。", "",
    "## 产物与复现命令", "",
    "- `round1_results/diagnostic_20261113_a/diagnose_round1.py`：只读离线推理与日志重算脚本；不含 optimizer/backward 调用。",
    "- `round1_results/diagnostic_20261113_a/inference.log`：完整诊断日志。",
    "- `artifacts/inference.json`、`policy_*.json`：全部 logits、概率、熵、枚举收益及重放检查。",
    "- `artifacts/state_component_probabilities.csv`、`enumerated_action_combinations.csv`、`policy_summary.csv`：完整精度表。",
    "- `artifacts/log_analysis.json`：逐运行/逐组件系数分布、value counts、norm/clip统计；包含 smoke。",
    "- `artifacts/paired_results.json/csv`、`outcome_prefix_checks.json`、`state_sampling.json`：配对与采样核验。",
    "- `artifacts/inputs_before.json`、`readonly_integrity.json`：166 个输入文件完整性记录。",
    "",
    "上述 artifacts 路径相对 `round1_results/diagnostic_20261113_a/`。原训练日志、报告、adapter、模型文件均保留原状；本次未同步或改写远端仓库。", "",
    "```bash", "cd /mnt/d/Proj/harness-rsi-survey",
    ".venv-round1/bin/python -u round1_results/diagnostic_20261113_a/diagnose_round1.py",
    "python3 round1_results/diagnostic_20261113_a/build_report.py", "```", "",
    "这是本次执行的脚本命令；脚本有防覆盖检查，重复诊断应使用新的诊断输出目录，不能覆盖现有产物。没有保存历史中间 adapter/策略概率，因此本报告不提供虚构的期望收益学习曲线或达到目标收益的时间。"]
TARGET.write_text("\n".join(L)+"\n",encoding="utf-8")
print("WROTE",TARGET)
print("INITIAL",base["mean_expected_reward"],"MEANS",means)
print("PAIRED",json.dumps(paired))
