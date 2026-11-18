"""Read-only analysis of the frozen pilot after the worker exits."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "adapted_grpo_rloo_v1"
sys.path.insert(0, str(PREVIOUS))
from common import dump, read, sha
from semantic_audit import normalized

def maybe(path, default=None):
    return read(path) if path.exists() else default

def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

def main():
    out = HERE / "execution"
    exit_report = read(HERE / "EXIT.json")
    if not exit_report["model_process_exited"]:
        raise RuntimeError("Worker exit unconfirmed")
    teacher = read(HERE / "teacher/TEACHER.json")
    from tokenizers import Tokenizer
    model_spec = read(PREVIOUS / "MODEL_SPEC.json")
    tokenizer = Tokenizer.from_file(str(Path(model_spec["native_path"]) / "tokenizer.json"))
    lengths = {f"demo_{row['index']}": len(tokenizer.encode(row["reply"], add_special_tokens=False).ids) + 1
               for row in teacher["rows"] if row["reply"]}
    transport = json_lines(HERE / "teacher/TRANSPORT.jsonl")
    usage = [row["usage"] for row in transport if row.get("usage") is not None]
    sft = json_lines(out / "SFT_STEPS.jsonl")
    screening = maybe(out / "SFT_SCREENING.json", [])
    grpo = maybe(out / "GRPO_TRAINING.json")
    rollouts = json_lines(out / "GRPO_ROLLOUTS.jsonl")
    final = maybe(out / "RESULTS.json", {})
    failure = maybe(out / "FAILURE.json")
    counters = {row["counter"]: row["value"] for row in json_lines(out / "COUNTERS.jsonl")}
    checkpoint_manifest = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.suffix in (".pt", ".safetensors"):
            checkpoint_manifest.append({"path": str(path.relative_to(HERE)), "bytes": path.stat().st_size,
                                        "sha256": sha(path), "local_only": True})
    effects = []
    seed_file = out / "seed.py"
    if seed_file.exists():
        parent_ast = normalized(seed_file.read_text())
        for f in sorted(out.glob("*_candidate.json")):
            row = read(f)
            src = out / (row["key"] + "_candidate.py")
            code = src.read_text() if src.exists() else None
            evaluation = row["evaluation"]
            equal = None
            if code:
                try:
                    equal = normalized(code) == parent_ast
                except SyntaxError:
                    pass
            effect = {"key": row["key"], "status": evaluation["status"], "score": evaluation["solver_score"],
                      "explicit_noop": row["explicit_noop"], "reachable_ast_equal_seed": equal,
                      "parse_errors": row["parse_errors"], "static_detail": row["static_detail"]}
            if "_test_" in row["key"]:
                pair = []
                for i in range(2):
                    seed_log, candidate_log = out / f"seed_test_{i}.json", out / f"{row['key']}_{i}.json"
                    if seed_log.exists() and candidate_log.exists():
                        base, candidate = read(seed_log), read(candidate_log)
                        pick = lambda x: [e for e in x["events"] if e["kind"] == "solver"]
                        pair.append({"index": i, "same_solver_request": pick(base) == pick(candidate),
                            "same_answer": base["verdict"].get("result",{}).get("answer") ==
                                candidate["verdict"].get("result",{}).get("answer")})
                effect["paired_traces"] = pair
            effects.append(effect)
    dump(HERE / "OBSERVATIONS.json", {
        "teacher_requests": teacher["attempted"], "teacher_usage": usage, "counters": counters,
        "teacher_response_tokens_including_eos": lengths,
        "checkpoints": checkpoint_manifest, "training_steps_sft": sft, "training_grpo": grpo,
        "candidate_effects": effects, "exit": exit_report,
    })

    acceptance = sum(x["accepted"] for x in screening)
    lines = ["# Reasoning Gym 小试结果", "",
        f"教师完成 {sum(x['status']=='completed' for x in teacher['rows'])}/{teacher['attempted']} 个请求，"
        f"{acceptance} 条示范通过筛选。实际 SFT 更新 {len(sft)} 次，"
        f"GRPO 更新 {int(bool(grpo and grpo['updated']))} 次。",
        "", "本轮使用 GLM-5.3 教师和本地 Qwen3-1.7B NF4 学生。"
        "冻结 Executor 使用相同基座，禁用 Proposer adapter。原论文 SFT 产物和35B教师未取得，"
        "因此结果属于单卡适配。[来源核查](SOURCE_CHECK.md) [冻结方案](PLAN.md)",
        "", "## 教师筛选", "",
        "| 候选 | 原 Harness 任务分 | 入选门槛 | 候选任务分 | 学生回复 token（含 EOS） | 结果 |",
        "|---|---:|---:|---:|---:|---|"]
    for row in screening:
        effect = next((x for x in effects if x["key"] == row["key"]),{})
        status = effect.get("status") or row.get("status")
        if status == "ok":
            status = "未达筛选标准"
        result = "入选" if row["accepted"] else (row.get("reason") or status or "未达筛选标准")
        lines.append(f"| {row['key']} | {row.get('parent_score','—')} | {row.get('threshold','—')} | "
                     f"{row.get('score','—')} | {lengths.get(row['key'],'—')} | {result} |")
    lines += ["", f"教师实际用量 {sum(x['input_tokens'] for x in usage)} 输入、"
              f"{sum(x['output_tokens'] for x in usage)} 输出 token，覆盖 {len(usage)}/{teacher['attempted']} 个请求。"
              "服务端金额字段为空。原始提议、接口记录、筛选分数及拒绝理由均随运行保存。"]
    for row in screening:
        key = row["key"]
        traces = []
        for i in range(2):
            trial = maybe(out/f"{key}_{i}.json")
            if trial:
                verdict = trial["verdict"]
                traces.append({"index": i, "solver_calls": verdict["calls"],
                               "path": verdict.get("result",{}).get("traces",{}).get("method")})
        if traces:
            metrics = read(out/f"{key}_scores.json")
            pair = [item["score"] for item in metrics["per_item"]]
            lines.append(f"- {key} 两道筛选题的得分为 {pair}，执行路径为 `{traces}`。")
    if sft:
        lines += ["", f"SFT loss 首末记录为 {sft[0]['loss']:.5f}、{sft[-1]['loss']:.5f}。"
                  "这是示范拟合监控，单个 step 可能来自不同示范。权重已保存为可重载 adapter。"]
    if grpo is not None:
        lines += ["", f"GRPO 组奖励 {grpo['rewards']}，advantage {grpo['advantages']}，"
                  f"非零候选 {grpo['nonzero_advantages']}/{grpo['group_size']}。"]
        if not grpo["updated"]:
            lines += ["同奖组跳过了反向和更新，GRPO 终态保存为 SFT 权重的相同副本。"]
    if failure:
        lines += ["", f"运行在 `{failure['error']}` 停止。已保存失败时的日志。"]
    lines += ["", "## 独立对照", "",
         "| 条件 | 候选 | 可运行候选 | 答对/实际执行 | 两道题的平均任务分 |",
         "|---|---:|---:|---:|---|"]
    seed = final.get("seed_test", maybe(out/"seed_test_scores.json"))
    if seed:
        lines.append(f"| Seed Harness | — | — | {seed['successes']}/{seed['n_total']} | "
                     f"{[r['score'] for r in seed['per_item']]} |")
    for stage in ("base","sft","grpo"):
        rows = final.get("proposers", {}).get(stage) or [
            read(f) for f in sorted(out.glob(f"{stage}_test_*_candidate.json"))]
        if not rows:
            lines.append(f"| {stage.upper()} Proposer | 缺失 | — | — | — |")
            continue
        evals = [row["evaluation"] for row in rows]
        successful = sum(e["successes"] for e in evals)
        actual = sum(e["n_total"] for e in evals)
        scores = [[item["score"] for item in e["per_item"]] or [0.,0.] for e in evals]
        per_item = [sum(pair)/len(pair) for pair in zip(*scores)]
        lines.append(f"| {stage.upper()} Proposer | {len(rows)} | "
            f"{sum(e['status']=='ok' for e in evals)} | {successful}/{actual} | {per_item} |")
    lines += ["", "独立集只有两道 count_primes 题。相同题在两个候选之间重复，"
        "有效样本量不能按候选与题的乘积计算。未执行的候选在策略平均任务分中计 0，"
        "在实际执行分母中排除。逐题分、补丁语义和实际请求差异见原始执行记录及 OBSERVATIONS.json。",
        "", "分工在数据预处理时固定。训练和教师筛选不读取独立评价题或答案。"
        "评价脚本在 TRAINING_SEALED.json 生成后才打开测试文件并校验哈希。"
        "冻结方式和数据文件的实际哈希以 SEAL.json 为准。CONFIG.json 中继承自上轮的 "
        "data_sha256 与 plan_sha256 对应上轮资产。",
        "", "## 完成度与资源", "",
        f"本地耗时 {exit_report['elapsed_seconds']:.1f} 秒，退出码 {exit_report['code']}。"
        f"一次性计数为 `{json.dumps(counters, ensure_ascii=False)}`。",
        "", "复现命令使用前一轮已经固定的 WSL Python 环境。在仓库根目录按顺序运行 "
        "`teacher_prompt.py`、`check_cpu.py`、`prepare.py`，Windows Node 执行 "
        "`collect_teacher.mjs`，随后由 WSL Python 执行 `launch.py`。实际执行的 CPU 输出、"
        "冻结数据、配置、教师接口记录、完整补丁与模型检查点校验值均保留。"
        "本地检查点包含可重载 adapter 和已执行阶段的优化器状态。"]
    if not acceptance:
        lines += ["", "**MODIFY**。预算内没有入选示范，三阶段比较受阻。应先确认教师能在既定协议和长度内生成通过实测筛选的完整修改。"]
    elif grpo is None or not grpo["updated"]:
        lines += ["", "**MODIFY**。本轮没有形成更新后的 GRPO 策略。SFT 的独立结果按上述小样本报告，GRPO 学习与算法差异仍缺证据。"]
    else:
        lines += ["", "**GO**。单卡三阶段流程通过。本轮仅有一个训练组和两道独立题，统计结论需要另外设计。"]
    (HERE/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")

if __name__ == "__main__":
    main()

