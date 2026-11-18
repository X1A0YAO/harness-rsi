"""Read-only report for the completed single-line probe."""
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adapted_grpo_rloo_v1"))
from common import read, sha
from probe import TARGET, LIMIT

def maybe(path, default=None):
    return read(path) if path.exists() else default

def main():
    out = HERE / "execution"
    exit_report = read(HERE / "EXIT.json")
    if not exit_report["model_process_exited"]:
        raise RuntimeError("Worker exit unconfirmed")
    for name, expected in maybe(out/"INPUT_SHA256.json",{}).items():
        path = out/"seed.py" if name == "reasoning_gym_baseline.py" else HERE/name
        # The copied seed has normalized line endings, so check the pinned source bytes.
        if name == "reasoning_gym_baseline.py":
            from probe import PARENT
            path = PARENT
        if sha(path) != expected:
            raise RuntimeError(f"Frozen input changed: {name}")
    overall = maybe(out/"RESULTS.json",{})
    local = overall.get("local") or [read(p) for p in sorted(out.glob("local_*_result.json"))]
    remote = overall.get("glm") or maybe(out/"GLM_COMPLETE.json",None) or [read(p) for p in sorted(out.glob("glm_*_result.json"))]
    failure = maybe(out/"FAILURE.json")
    glma = maybe(out/"glm/RESPONSES.json")
    baseline = maybe(out/"seed.json")
    checked = sum(x.get("passed") is not None for x in local)
    hits = sum(x.get("passed") is True for x in local)
    lines = ["# 本地 Proposer 单行代码修改诊断", "",
             f"本地 Qwen3-1.7B 命中 {hits}/{checked} 个已完成候选。计划采样数为4。"]
    if checked == 4 and hits:
        lines.append("按预定分支，本轮未触发 GLM-5.3。")
    if failure or exit_report["exit_code"]:
        lines += ["", f"基础设施或运行异常单列。退出码 {exit_report['exit_code']}。"
                  f"错误记录为 `{(failure or {}).get('error','见 RUN.log')}`。"]
    lines += ["", "四次生成使用同一份 Seed 源码和公开反馈，评分题及 Solver seed 逐项固定。"
              "完整回复用同一 Qwen tokenizer 计数并加 EOS，上限为768。"
              "通过要求只修改指定的源码行且运行后只改变该 system message 中对应的文字。"
              "正确性无需评分。", "",
              "| 样本 | 回复 token（含 EOS） | 官方解析 / 静态检查 | 只改目标行 | 执行 | 变更的 message 字段 | 通过 |",
              "|---|---:|---|---|---|---|---|"]
    for row in local+remote:
        if row.get("passed") is None:
            lines.append(f"| {row['key']} | — | {row.get('infrastructure_status','缺失')} | — | — | — | 未判定 |")
            continue
        comparison = row["message_comparison"]
        if comparison and "changed_fields" in comparison:
            fields = ", ".join(f"messages[{x['index']}].{x['field']}" for x in comparison["changed_fields"]) or "无"
        elif comparison:
            fields = "多次请求，详见轨迹"
        else:
            fields = "—"
        lines.append(f"| {row['key']} | {row['qwen_reply_tokens_with_eos']} | {row['parse_status']} / {row['status']} | "
                     f"{'是' if row['only_target_line_changed'] else '否'} | {row['execution_status'] or '—'} | "
                     f"{fields} | {'是' if row['passed'] else '否'} |")
    lines += ["", f"原请求的目标片段为 `{ast.literal_eval(TARGET.strip())}`。"]
    for row in local+remote:
        if row.get("replacement") is not None:
            c = row.get("message_comparison") or {}
            actual = next((f for f in c.get("fields",[]) if f["index"] == 0 and f["field"] == "content"),None)
            if c.get("only_target_message_changed"):
                after = actual["after"][-len(row["replacement"]):]
                lines.append(f"- {row['key']} 发送给 Solver 的新片段为 `{after}`。其余消息和调用参数逐项相同。")
            else:
                lines.append(f"- {row['key']} 的源码替换为 `{row['replacement']}`。实际请求核对未通过。")
    lines += ["", "逐字段记录和实际发送的完整请求见 execution/ 下的 *_message_diff.json 与运行轨迹。"
              "原始生成、应用后的源码和统一 diff 均已保留。"]
    if overall:
        counts = overall["final"]["counts"]
        lines += ["", f"本地 GPU 加载 {counts['model_loads']} 次，Proposer {counts['proposer_requests']} 次，"
                  f"Solver {counts['solver_requests']} 次，任务执行 {counts['task_executions']} 次，"
                  f"生成 {counts['new_tokens']} token。反向和更新均为0。"
                  f"外部监督耗时 {exit_report['elapsed_seconds']:.1f} 秒。"]
    if glma:
        usage = [r["usage"] for r in glma["rows"] if r.get("usage")]
        recorded = (f"有记录的用量为 {sum(x['input_tokens'] for x in usage)} 输入与 "
                    f"{sum(x['output_tokens'] for x in usage)} 输出 token。" if usage else "用量和费用未知。")
        lines += ["", f"GLM-5.3 尝试 {glma['attempted']}/4 次。有用量的响应 {len(usage)} 次。"
                  f"{recorded}"
                  "远侧配置上限为4096，最终回复按本地768 token 准入。"
                  "桥接把相同的提示内容以角色标签串接到用户消息，保留原服务的系统配置。"
                  "远端无法设定与本地相同的可复现种子和采样参数。"]
    (HERE/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

if __name__ == "__main__":
    main()

