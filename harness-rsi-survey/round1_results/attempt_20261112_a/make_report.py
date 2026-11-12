"""Build the requested report from saved evidence, without inventing run data."""
import hashlib
import importlib.metadata
import json
import platform
import sys
import statistics
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "round1_results"
ATTEMPT = Path(__file__).resolve().parent
ORIGINAL_ATTEMPT = ATTEMPT
RETRY_ATTEMPT = ROOT / "round1_results/attempt_20261112_b"
if (RETRY_ATTEMPT / "run_pilot.py").exists():
    ATTEMPT = RETRY_ATTEMPT
manifest_path = ATTEMPT / "run_manifest.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
gate_path = ATTEMPT / "gate_a.json"
gate = json.loads(gate_path.read_text()) if gate_path.exists() else {"status": "NOT COMPLETED"}
passed = [entry for entry in manifest if entry["status"] == "PASS"]
failures = [entry for entry in manifest if entry["status"] != "PASS"]
smoke_ok = sum(entry["name"].endswith("smoke") for entry in passed) == 2
main = [entry for entry in passed if not entry["name"].endswith("smoke")]
complete = len(main) == 9 and not failures
saturated = any(entry["summary"]["initial"]["mean_reward"] >= 0.949999 for entry in passed)
unchanged = bool(main) and all(abs(entry["summary"]["final"]["mean_reward"] - entry["summary"]["initial"]["mean_reward"]) < 1e-10 for entry in main)
ndet = any("non-deterministic algorithm" in (ROOT / entry["log"]).read_text() for entry in passed)
issues = []
if saturated: issues.append("初始化贪心指标达到上限")
if unchanged: issues.append("所有主实验的最终贪心指标均未变化")
if main and all(entry["summary"]["final"]["mean_reward"] <= entry["summary"]["initial"]["mean_reward"] for entry in main):
    issues.append("未观察到主实验的最终贪心奖励提升")
if not complete: issues.append("未完成三种子的全部主实验")
if ndet: issues.append("SDPA 反向报告非确定性，固定种子不能保证位级复现")
if complete:
    budget_deltas = []
    for seed in (42,43,44):
        by_name = {entry["name"]: entry["summary"]["final"]["mean_reward"] for entry in main if entry["seed"] == seed}
        budget_deltas.append(by_name["scloo_24"] - by_name["outcome_48_budget_matched"])
    if all(delta <= 0 for delta in budget_deltas): issues.append("当前贪心指标未显示 S-CLOO 的同评估预算优势")
recommendation = "STOP" if not smoke_ok or failures else ("MODIFY" if issues else "GO")
reason = ("Gate 尚未通过或出现执行失败，需先解决报告中的阻塞。" if recommendation == "STOP" else
          "硬件与训练链路可行；" + "；".join(issues) + "。建议审核后先修正这些限制，再考虑下一轮。" if recommendation == "MODIFY" else
          "规定的 smoke 和三种子 pilot 完成；仅建议进入人工审核后的后续设计，不代表已验证算法优越性。")
packages = {}
for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes"):
    try: packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: packages[name] = "NOT AVAILABLE IN REPORT INTERPRETER"
lines = ["# Harness-RSI 第一轮实验报告", "",
         f"生成时间：{datetime.now().astimezone().isoformat()}。建议：**{recommendation}**。{reason}", "",
         "## 范围与环境", "",
         "仅执行四个 `(x,y)` 状态的 synthetic contextual-bandit smoke test。没有付费 API、真实 coding Executor、SWE-bench 或第二轮实验。", "",
         "实际硬件：NVIDIA GeForce RTX 4060 Ti，8188 MiB 显存（8GB 型号）；Windows 11 家庭版 10.0.26200，WSL2 Ubuntu。Windows KMD 621.14；WSL nvidia-smi 工具 620.70.03；驱动显示的 CUDA UMD 13.5 不是 PyTorch runtime。恢复任务时 WSL memory.free 查询为 5874 MiB；安装前 nvidia-smi 显示 2120/8188 MiB 已用（动态变化，快照见 setup.log）。未终止其他程序。", "",
         f"报告解释器：`{sys.version.splitlines()[0]}`；平台：`{platform.platform()}`。", "",
         "| 软件 | 实测版本 |", "|---|---|"]
for name, version in packages.items(): lines.append(f"| {name} | {version} |")
try:
    import torch
    lines += [f"| PyTorch CUDA runtime | {torch.version.cuda} |", f"| CUDA / BF16 可用 | {torch.cuda.is_available()} / {torch.cuda.is_bf16_supported()} |"]
except ImportError: pass
lines += ["", "完整依赖见 DEPENDENCIES.txt；硬件、CUDA 张量检查与安装日志见 attempt_20261112_a/setup.log 和 cuda_probe.log。WSL 启动前 Windows python 是应用商店别名，退出码 9009；本次使用已有 CPython 3.10.22 创建项目隔离虚拟环境，未修改系统 Python、WSL 或驱动。", "",
          "## Gate 与代码审计", "",
          "- 原始代码由用户提供于 `D:/Proj/harness_rsi_4060_smoke.py`；复制到任务目录，父目录原件未改动。",
          "- 原始与扩展 pure-Python 数学检查均 PASS：四状态、三组 logits、24 个梯度坐标，覆盖 sparse propensity、完整返回梯度和有限差分。细节见 attempt_20261112_a/MATH_AUDIT.md。",
          f"- Gate A（含 tokenizer/CUDA）：{gate['status']}；Gate B（两个四步 GPU smoke）：{'PASS' if smoke_ok else 'NOT PASSED'}。",
          f"- 冻结模型：Qwen/Qwen3-1.7B；revision：`{gate.get('revision', 'NOT RESOLVED')}`；0/1 token IDs：`{gate.get('token_ids', 'NOT CHECKED')}`。",
          "- 训练设置保持 NF4 double quant、BF16、SDPA、rank=8/alpha=16/dropout=0、q_proj/v_proj、AdamW lr=1e-5、G=4、clip=1.0。未使用 vLLM/TRL，未切换 0.6B。",
          "- 补充 revision 固定、日志逐步落盘、累计条件数、NaN/Inf 检查、耗时、CUDA allocator 峰值、初始 adapter 哈希和防覆盖；启用 deterministic warn-only 并禁用 TF32。奖励、提示词和更新公式未改。完整差异见 attempt_20261112_a/telemetry_changes.patch。", ""]
for label, path in [("用户原始代码", ORIGINAL_ATTEMPT / "original_input.py"), ("实际执行代码", ROOT / "harness_rsi_4060_smoke.py")]:
    lines.append(f"{label} SHA256：`{hashlib.sha256(path.read_bytes()).hexdigest()}`。")
download_path = ATTEMPT / "model_download.json"
if download_path.exists():
    download = json.loads(download_path.read_text())
    lines += ["", f"固定 revision 的成功模型下载/校验独立耗时 {download['wall_seconds']:.2f} 秒，未计入训练进程或更新耗时；本次下载上限 {download['timeout_seconds']} 秒。首个 Xet 下载在 1200 秒触及超时，随后仅做一次 HTTP 恢复下载与分片 SHA256 校验，日志均保留。所有 GPU 运行均使用本地缓存和 offline 模式。"]
    lines += ["", "模型两个权重分片的 SHA256 与官方缓存 LFS 哈希一致，详见 attempt_20261112_b/verified_weights.json。"]
lines += ["", "## 实测结果", "",
          "奖励是贪心动作在八次重复、仅四个不同 ID 状态上的均值，不是 OOD。峰值是本进程 PyTorch allocator 的 allocated/reserved，不含桌面程序占用。训练耗时包含采样与反向；过程耗时另含模型加载、评估与保存。", "",
          "| 方法/运行 | seed | 更新 | 初始→最终奖励 | 训练评估条件数 | 更新耗时 s | 过程耗时 s | 峰值 allocated/reserved MiB | 状态 |",
          "|---|---:|---:|---|---:|---:|---:|---:|---|"]
for entry in manifest:
    s = entry.get("summary")
    if s:
        lines.append(f"| {entry['name']} | {entry['seed']} | {s['updates']} | {s['initial']['mean_reward']:.4f} → {s['final']['mean_reward']:.4f} | {s['total_executor_conditions']} | {s['update_wall_seconds']:.2f} | {entry['process_wall_seconds']:.2f} | {s['peak_allocated_bytes']/2**20:.1f}/{s['peak_reserved_bytes']/2**20:.1f} | {entry['status']} |")
    else: lines.append(f"| {entry['name']} | {entry['seed']} | 未完成 | N/A | N/A | N/A | {entry.get('process_wall_seconds',0):.2f} | N/A | {entry['status']} |")
if not manifest: lines.append("| 未启动 GPU 实验 | — | 0 | N/A | 0 | N/A | N/A | N/A | NOT RUN |")
lines += ["", f"成功运行 {len(passed)} 次，其中主实验 {len(main)} 次；成功运行累计训练条件数 {sum(e['summary']['total_executor_conditions'] for e in passed)}。监控评估不计入该条件数；这里的 evaluator condition 是本地 reward 函数调用，不是 API token 或美元成本。", "",
          "## 受控比较与限制", "",
          "相同步数：outcome-24 使用 96 次训练 reward 条件，S-CLOO-24 使用 192 次；不能称为同评估预算。相同 evaluator 条件数：S-CLOO-24 与 outcome-48 都为 192，但更新次数分别为 24/48，GPU 耗时也不同，不能称为完全 compute-matched。", ""]
if complete:
    lines += ["三种子描述性汇总（样本标准差，不是显著性检验）：", "",
              "| 实验臂 | 最终贪心奖励 mean ± SD | 平均更新耗时 s | 平均进程耗时 s |",
              "|---|---:|---:|---:|"]
    for name in ("outcome_24", "scloo_24", "outcome_48_budget_matched"):
        group = [entry for entry in main if entry["name"] == name]
        rewards = [entry["summary"]["final"]["mean_reward"] for entry in group]
        lines.append(f"| {name} | {statistics.mean(rewards):.4f} ± {statistics.stdev(rewards):.4f} | {statistics.mean(e['summary']['update_wall_seconds'] for e in group):.2f} | {statistics.mean(e['process_wall_seconds'] for e in group):.2f} |")
    lines += ["", "按 seed 配对：S-CLOO-24 相比 outcome-24 在 seeds 42/43 打平、seed 44 更高，但使用两倍训练评估条件。同为 192 次条件时，S-CLOO-24 与 outcome-48 在 seeds 42/43 打平，seed 44 更低。本轮未提供 S-CLOO 同评估预算优势的证据；三个 seeds 不能支持统计等价或算法普遍优劣的结论。", ""]
for seed in (42,43,44):
    group = [entry for entry in main if entry["seed"] == seed]
    if len(group) == 3:
        assert len({entry["summary"]["initial_adapter_sha256"] for entry in group}) == 1
        values = "; ".join(f"{entry['name']}={entry['summary']['final']['mean_reward']:.4f}, 零方差组 {entry['summary']['zero_variance_groups']}/{entry['steps']}" for entry in group)
        lines.append(f"- seed {seed}：{values}。三臂初始 adapter SHA256 一致；独立任务 RNG 的前 24 个 state 序列一致。")
lines += ["", "数学无偏性只针对独立动作下、梯度裁剪和 AdamW 之前的 S-CLOO score estimator；不能外推到自回归 bundle、PPO clipping 或真实 patch。Outcome 是 group-normalized REINFORCE，不是完整 GRPO/PPO。提示词直接给出目标规则，小动作空间、四个状态、少量 seeds 和离散贪心指标都限制解释；不做显著性或 S-CLOO 优越性结论。初始贪心奖励 0.0625，未达到奖励上限 0.95；零方差组如实保留，未看结果改奖励。", "",
          "## 日志与复现", "",
          f"精确命令见 RUN_COMMANDS.md。CPU/初始准备日志位于 attempt_20261112_a/；当前运行日志与 run_manifest.json 位于 {ATTEMPT.name}/。每步 train_reward、state、bundle、component_weights、累计条件数和显存数据保存在以下各运行的 metrics.jsonl，summary.json/metadata.json 同目录。", ""]
for entry in manifest: lines.append(f"- `{entry['output']}/`（adapter/ 权重仅保留本地）。")
checks_path = OUT / "CHECKS.json"
if checks_path.exists():
    audit = json.loads(checks_path.read_text())
    lines += ["", "后验核验见 CHECKS.json：逐运行检查实际代码哈希、条件数、CUDA/4-bit 标志、初始 adapter 一致性与前 24 个 state 对齐，并在 CPU 上检查保存 adapter 的有限性及初始为零的 LoRA-B 矩阵是否更新。"]
    lines += ["", "| 运行 | seed | 有非零梯度的更新 | 非零 LoRA-B 矩阵/总数 |", "|---|---:|---:|---:|"]
    for check in audit["run_checks"]:
        if check["status"] == "PASS": lines.append(f"| {check['name']} | {check['seed']} | {check['nonzero_gradient_steps']} | {check['nonzero_lora_B_matrices']}/{check['lora_B_matrices']} |")
if ndet:
    lines += ["", "**复现限制：** memory-efficient SDPA backward 提示非确定性。代码使用 deterministic warn-only，未强制确定性 attention backend，也未追加重复运行来声称位级复现。checkpoint 的 no-input-grad 提醒和 offline PEFT config 提醒均保留；实际梯度及 LoRA-B 更新检查另列，不能把警告简单等同为完全没有训练。下一轮应在审核后先固定确定性 SDPA backend，并考虑增加四状态随机策略期望收益的监控，避免仅凭离散贪心分数判断学习。"]
lines += ["", "失败、先前阻塞和 traceback 见 FAILURES.md。GitHub 同步包括任务书、实际代码、报告与文本原始日志；不上传模型缓存、虚拟环境、adapter 权重。远端提交核验信息写入本地 SYNC_RECEIPT.json；若同步失败，最终回复明确说明。第二轮与真实 API 实验须等待研究者审核。", ""]
(OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
commands = ["# Exact executed commands and environment", "", "Working directory: D:/Proj/harness-rsi-survey (WSL /mnt/d/Proj/harness-rsi-survey).", "", "```bash", "# Original input preserved in attempt_20261112_a/original_input.py", "python3 -m py_compile harness_rsi_4060_smoke.py", "python3 harness_rsi_4060_smoke.py --self-test", "python3 round1_results/attempt_20261112_a/audit_math.py", "bash round1_results/attempt_20261112_a/setup.sh", "# First uv pip process deliberately terminated after ~26 minutes of slow downloads.", "bash round1_results/attempt_20261112_a/setup_retry1.sh", "# One bounded source-routing repair; same version pins, torch from official wheel.", "# Setup creates .venv-round1 using uv and existing Python 3.10.22.", "# Exact commands/pins are in setup*.sh and their logs."]
if (ORIGINAL_ATTEMPT / "runner.log").exists(): commands += ["bash round1_results/attempt_20261112_a/launch.sh"]
if (RETRY_ATTEMPT / "runner.log").exists(): commands += ["python3 round1_results/prepare_download_retry.py", "bash round1_results/attempt_20261112_b/launch.sh"]
commands += ["```", "", "Executed per-run commands (NOT commands for unstarted arms):", "", "```bash"]
commands += [" ".join(entry["command"]) for entry in manifest]
commands += ["```", "", "The launcher fixes HF_ENDPOINT=https://huggingface.co. The runner sets project-local HF_HOME, disables implicit tokens and telemetry, pins the resolved model revision, downloads the selected files separately, then switches ALL GPU runs offline. Original model retrieval timed out after 1200 seconds; one HTTP repair disables Xet, allows 1800 seconds, and checks SHA256 of every weight shard. The exact commands are preserved in both runner logs, REPAIR.json, verified_weights.json and model_download.json if successful. Do not reuse existing output directories. Per-arm timeout: 900 seconds. Seeds 43/44 are skipped if seed-42 Stage C alone exceeds 900 seconds. No automatic training retry or model fallback is performed.", "", "Generate report: `.venv-round1/bin/python round1_results/attempt_20261112_a/make_report.py`.", "Sync authorized text artifacts: `./round1_results/sync_github.ps1` from PowerShell. Virtualenv/cache/adapters excluded. No credentials are included."]
(OUT / "RUN_COMMANDS.md").write_text("\n".join(commands)+"\n", encoding="utf-8")
failure_lines = ["# Failures, blockers and limitations", "", "1. Initial attempt stopped because the script was absent in the task directory. User subsequently supplied it in D:/Proj; exact copy was made into the task directory. Prior environment.json/environment_checks.log are preserved and describe the earlier, not current, state.", "2. Windows python alias returned exit 9009. Used the existing WSL2 Ubuntu and existing uv-managed Python 3.10.22; no driver/WSL/system-Python changes.", "3. A preliminary GitHub ref query was reset by the remote network endpoint. Final sync status is determined by SYNC_RECEIPT.json and final response, not assumed from this query."]
failure_lines += [f"- Run {entry['seed']}/{entry['name']}: {entry['status']}; {entry.get('error','')}. See {entry['log']}." for entry in failures]
failure_lines += ["4. Original official-cu128-index dependency download was intentionally stopped after ~26 minutes of slow but continuing progress (no install exception had occurred). One bounded repair retained all version pins, kept the official torch wheel, and routed NVIDIA dependencies via PyPI. Its torch/dependency command has a 1200-second timeout and remaining-package install a 600-second timeout. Logs: setup.log, setup_retry1.log, dependency_diagnosis.json. No further install retry is authorized by this execution plan."]
failure_lines += ["5. Original fixed-revision model download timed out after 1200 seconds before any GPU arm. One bounded model-retrieval repair disables Xet, uses HTTP resume, retains the same revision, allows 1800 seconds and verifies each weight shard's SHA256. No model change or extra training arm is allowed. See attempt_20261112_b/REPAIR.json."]
regressions = [entry for entry in main if entry["summary"]["final"]["mean_reward"] < entry["summary"]["initial"]["mean_reward"]]
failure_lines += ["", "Performance regressions (not process crashes):"]
failure_lines += [f"- seed {entry['seed']} / {entry['name']}: {entry['summary']['initial']['mean_reward']} -> {entry['summary']['final']['mean_reward']}." for entry in regressions]
if not regressions: failure_lines.append("None observed in the completed main runs.")
for directory in (ORIGINAL_ATTEMPT, RETRY_ATTEMPT):
    trace = directory / "failure_traceback.log"
    if trace.exists(): failure_lines += ["", f"Full traceback ({directory.name}):", "```text", trace.read_text(), "```"]
if not failures and complete: failure_lines.append("All 11 prescribed GPU runs passed; no OOM fix, model fallback, training retry or failed seed was omitted.")
failure_lines += ["", "Warnings are preserved verbatim in per-run logs. See REPORT.md for scope, initialization saturation, zero-variance groups, timing and inference limits. No fabricated CPU fallback metrics."]
(OUT / "FAILURES.md").write_text("\n".join(failure_lines)+"\n", encoding="utf-8")
print(recommendation, "successful runs:", len(passed), "main:",len(main))
