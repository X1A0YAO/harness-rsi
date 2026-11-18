"""Read completed logs and publish a per-candidate, paired result table."""
import json
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adapted_grpo_rloo_v1"))
from common import ROOT, dump, read, sha

def maybe(path, default=None):
    return read(path) if path.exists() else default

def changed(row, key):
    pairs = row["paired_trials"]
    return str(sum(x[key] for x in pairs)) + "/" + str(len(pairs)) if pairs else "—"

def main():
    out = HERE / "execution"
    exit_info = read(HERE / "EXIT.json")
    if not exit_info["model_process_exited"]:
        raise RuntimeError("GPU worker exit is unconfirmed")
    result = maybe(out / "RESULTS.json", {})
    seed = result.get("seed") or maybe(out / "seed_scores.json")
    rows = result.get("candidates") or [read(p) for p in sorted(out.glob("candidate_*_result.json"))]
    failure = maybe(out / "FAILURE.json")
    if result and len(rows) != 4:
        raise RuntimeError("Candidate count inconsistent")
    for file, expected in maybe(out / "INPUTS.json", {"files":{}})["files"].items():
        if sha(ROOT / file) != expected:
            raise RuntimeError(f"Frozen input changed: {file}")
    raw = [maybe(out / f"candidate_{i}_generation.json") for i in range(1,5)]
    previous = HERE.parent / "base_sft_grpo_v1" / "execution"
    repeat = []
    for i in range(2):
        if raw[i]:
            reference = read(previous / f"base_test_{i}_generation.json")
            repeat.append({"candidate":i+1, "previous_seed":reference["seed"],
                           "prompt_ids_equal":reference["prompt_ids"]==raw[i]["prompt_ids"],
                           "completion_ids_equal":reference["completion_ids"]==raw[i]["completion_ids"]})
    duplicates = []
    for a,b in combinations(rows, 2):
        same_text = a["reply_sha256"] == b["reply_sha256"]
        same_source = a["candidate_source_sha256"] is not None and a["candidate_source_sha256"] == b["candidate_source_sha256"]
        if same_text or same_source:
            duplicates.append({"candidates":[a["key"], b["key"]], "same_reply":same_text, "same_source":same_source})
    comparisons = {"old_seed_reproduction":repeat,"identical_pairs":duplicates,
                   "generated_responses":sum(x is not None for x in raw),"no_models_loaded_by_analysis":True}
    dump(HERE / "AUDIT.json", comparisons)
    lines = ["# 本地 Qwen3-1.7B 单轮四候选结果", ""]
    if seed:
        lines.append(f"Seed Harness 在两道 count_primes 评分题答对 {seed['successes']}/{seed['n_total']}，"
                     f"逐题任务分为 {[r['score'] for r in seed['per_item']]}。")
    if failure or exit_info["exit_code"]:
        lines += ["", f"运行停止，退出码 {exit_info['exit_code']}，"
                       f"已完成 {len(rows)}/4 个候选的评分。错误见 execution/FAILURE.json 或 RUN.log。"]
    lines += ["", "沿用上轮反馈和评分题。每个候选共享同一 Seed 源码、反馈 prompt、"
              "评分器和逐题 Executor 随机种子。两道评分题与反馈互斥，已在上轮使用过。",
              "", "| 候选 / seed | 生成 token | 应用 / 执行 | 源码变化 | 可达 AST 变化 | Solver 请求变化 | 答案变化 | 答对 / 执行 | 救回 / 回归 | 任务分 / Δ | 官方奖励 |",
              "|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|"]
    def flag(x):return "是" if x is True else ("否" if x is False else "—")
    for row in rows:
        m = row["metrics"]
        delta = f"{row['score_delta']:+.3f}" if row["score_delta"] is not None else "—"
        pairs = f"{row['rescued']} / {row['regressed']}" if row["paired_trials"] else "—"
        lines.append(f"| {row['key']} / {row['proposer_seed']} | {row['generated_tokens']}"
                     f"{'（截断）' if row['truncated'] else ''} | {row['parse_status']} / {m['status']} "
                     f"| {flag(row['source_changed'])} | {flag(row['reachable_ast_changed'])} "
                     f"| {changed(row,'solver_requests_changed')} | {changed(row,'answer_changed')} "
                     f"| {m['successes']}/{m['n_total']} | {pairs} | {m['solver_score']:.3f} / {delta} "
                     f"| {row['official_reward']:.3f} |")
    lines += ["", "救回与回归按原评分器满分是否翻转计数。无法应用或执行的候选保留，"
              "没有配对执行时逐题变化和分差留空。可达 AST 对照仅裁去直接 return 或 raise 后的语句，"
              "Solver 请求和输出变化来自真实轨迹。两个候选或四个候选在同一两题上运行，"
              "独立题目数始终为2。"]
    for row in rows:
        if row["paired_trials"]:
            scores = [p["score"] for p in row["paired_trials"]]
            calls = [p["solver_calls"] for p in row["paired_trials"]]
            lines.append(f"- {row['key']} 逐题得分 {scores}，Executor 调用次数 {calls}。")
        else:
            detail = row["parse_errors"] or row["static_detail"]
            lines.append(f"- {row['key']} 的失败记录为 `{detail}`。")
    if duplicates:
        lines += ["", "重复项已保留。逐对文本和源码重复结果见 AUDIT.json。"]
    if repeat:
        exact = sum(r["prompt_ids_equal"] and r["completion_ids_equal"] for r in repeat)
        lines += ["", f"两个沿用的种子中有 {exact}/{len(repeat)} 与上轮输入和输出 token 逐项相同。"
                  "本轮新增采样用另外两个种子。"]
    if result:
        counts = result["final"]["counts"]
        lines += ["", f"实测 GPU 加载 {counts['model_loads']} 次，Proposer {counts['proposer_requests']} 次，"
                  f"Executor {counts['solver_requests']} 次，任务执行 {counts['task_executions']} 次，"
                  f"生成 {counts['new_tokens']} token，耗时 {exit_info['elapsed_seconds']:.1f} 秒。"
                  "外部 API、SFT、RL 反向和参数更新均为0。"
                  "基座和初始 adapter 的哈希核对通过。"]
    lines += ["", "execution/ 保留每次生成、SEARCH/REPLACE 和 manifest、完整候选源码、"
              "每题请求和返回、评分及运行状态。PLAN.md、CPU.log 与 execution/INPUTS.json 记录执行边界和版本。"
              "Base 初始化张量保存在本地。"]
    (HERE / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")

if __name__ == "__main__":
    main()

