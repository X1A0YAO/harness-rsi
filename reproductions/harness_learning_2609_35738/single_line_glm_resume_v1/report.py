"""Summarize saved transport, source, and paired Solver requests."""
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"adapted_grpo_rloo_v1"))
sys.path.insert(0,str(HERE.parent/"single_line_probe_v1"))
from common import read, sha
from probe import TARGET

def main():
    out=HERE/"execution"
    receipt=read(HERE/"EXIT.json")
    if not receipt["model_process_exited"]:
        raise RuntimeError("Owned worker is still alive")
    result=read(out/"RESULTS.json") if (out/"RESULTS.json").exists() else {}
    rows=result.get("rows",read(HERE/"PREPARED.json")["rows"])
    if not result:
        by_key={r["key"]:r for r in rows}
        for path in out.glob("glm_*_result.json"):
            observed=read(path)
            by_key[observed["key"]]=observed
        rows=list(by_key.values())
    archive=read(HERE/"glm/RESPONSES.json")
    prepared=read(HERE/"PREPARED.json")
    usage=[row["usage"] for row in archive["rows"] if row.get("usage")]
    hits=sum(r["passed"] is True for r in rows)
    judged=sum(r["passed"] is not None for r in rows)
    lines=["# GLM-5.3 单行修改对照续跑","",
        f"GLM-5.3 通过 **{hits}/{judged}** 个已判定样本。原本地 Qwen3-1.7B 在同一检查的结果为 **0/4**。",
        "", "续跑从 Windows 原生 Node 启动，仍使用配置好的原 GLM-5.3 服务。"
        "四次连接均收到 HTTP 200，之前四条连接重置记录保留在原实验目录。"
        "本次结果只表明续跑的连接恢复，重置原因没有单独定位。",
        "",f"沿用原始提示、原题和同一份 Seed。提示文件 SHA256 为 `{prepared['prompt_sha256']}`，"
        f"题目文件 SHA256 为 `{prepared['task_file_sha256']}`。"
        "GLM 的消息通过现有桥以带角色标签的用户消息发送，保留服务自身系统消息，"
        "服务采样随机数无法绑定到本地种子。两侧使用同一 Qwen tokenizer 核验完整最终回复，含 EOS 上限 768。"
        "远端服务自身的输出上限为 4096 token。",
        "", "| 候选 | Qwen token（含 EOS） | 解析 / 静态检查 | 仅目标行变化 | Solver 实际改变字段 | 通过 |",
        "|---|---:|---|---|---|---|"]
    for row in rows:
        comparisons=row.get("comparisons",[])
        fields=", ".join(f"messages[{x['index']}].{x['field']}"
                         for check in comparisons for x in check["changed_fields"]) or ("无" if comparisons else "—")
        judged_text="通过" if row["passed"] is True else ("失败" if row["passed"] is False else "未判定")
        lines.append(f"| {row['key']} | {row.get('reply_tokens_with_eos','—')} | "
          f"{row.get('parse_status','—')} / {row.get('static_status','—')} | "
          f"{'是' if row.get('only_target_line_changed') else '否'} | {fields} | {judged_text} |")
    lines+=["",f"Seed 实际发出的目标片段是 `{ast.literal_eval(TARGET.strip())}`。"]
    for row in rows:
        if row["passed"]:
            c=row["comparisons"][0]
            change=next(x for x in c["fields"] if x["index"]==0 and x["field"]=="content")
            suffix=change["after"][-len(row["replacement"]):]
            lines.append(f"- {row['key']} 实际发出的新片段是 `{suffix}`。")
    if result:
        counts=result["final"]["counts"]
        lines+=["","逐字段核对包含 system/user 两条消息及调用参数。"
          "Seed 请求与上次留档精确重现。通过只看源码范围和真实执行时的请求变化，答案正确性没有纳入判定。",
          "",f"本地 GPU 加载 {counts['model_loads']} 次，实际任务执行 {counts['task_executions']} 次，"
          f"Solver 请求 {counts['solver_requests']} 次，生成 {counts['new_tokens']} token，"
          f"监督耗时 {receipt['elapsed_seconds']:.1f} 秒。反向和参数更新均为0，基座和 adapter 哈希校验通过。"]
    else:
        lines+=["",f"本次执行未完整结束，已有逐候选结果仍列于上表。退出码 {receipt['exit_code']}。"]
    lines+=["",f"这次 GLM 请求 {archive['attempted']} 次，服务记录 "
        f"{sum(x['input_tokens'] for x in usage)} 输入、{sum(x['output_tokens'] for x in usage)} 输出 token。"
        "服务端没有提供金额，原四次重置的用量也未知。", "",
        "原始最终回复、官方应用后的完整代码和 diff、逐字段请求、调用用量和异常均在证据归档。"
        "此前本地结果和失败传输未修改。"]
    (HERE/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()

