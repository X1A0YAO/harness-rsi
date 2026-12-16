"""Read-only paired accounting on held-out executions, after the whole schedule is sealed."""
from .config import read, need


def render(cfg, out, report):
    rows = report["rounds"]
    label = "合成流程测试（无真实模型结果）" if report["mode"] == "SYNTHETIC_ONLY" else "独立题配对回放"
    lines = [f"# Pi-RSI · {label}", "",
             f"种子 {cfg.seed}，{cfg.harness.mode}，Engineer 权重更新开关 {cfg.engineer.trainable}，"
             f"Mentor {cfg.mentor.level}，任务池 {cfg.task_pool.mode}。",
             (f"训练奖励来自两组共用的 {cfg.scoring} 道隐藏评分题。" if cfg.hidden_scoring else
              f"训练奖励来自各组原有的 {cfg.feedback} 道反馈题。") if cfg.harness.mode != "static"
             else "静态基线仅做独立评价。", "",
             f"独立题从 {rows[0]['correct']}/{report['n']} 变为 {rows[-1]['correct']}/{report['n']}，"
             f"相对初始救回 {len(report['rescued_vs_initial'])} 题，"
             f"回归 {len(report['regressed_vs_initial'])} 题。", "",
             "|轮次|程序来源|评分完整候选 / 总数|净正候选|更新 Engineer|更新 Mentor|独立题答对|较父版本救回|较父版本回归|",
             "|---|---|---|---|---|---|---|---|---|",
             f"|0|原生|—|—|—|—|{rows[0]['correct']}|—|—|"]
    result = dict(improved=0, unchanged=0, regressed=0)
    kept = set()
    cost = {k: 0 for k in ("tasks", "solver_calls", "solver_input_tokens", "solver_tokens",
                            "policy_input_tokens", "policy_output_tokens")}
    for t, row in enumerate(rows[1:], 1):
        r = read(out/f"r{t:03}"/"round.json")
        base = rows[t-1] if cfg.harness.mode == "recursive" else rows[0]
        need(r["parent"] == base["version"] and r["retained"] == row["version"], "audit version mismatch")
        for field in cost:
            cost[field] += r[field]
        candidates = r["candidates"]
        valid = [x for x in candidates if x["delta"] is not None]
        u, v = len(row["rescued"]), len(row["regressed"])
        if r["selected"]:
            result["improved" if u > v else "regressed" if u < v else "unchanged"] += 1
        if t < len(rows)-1:
            kept.update(q for q in row["rescued"] if not rows[0]["scores"][q])
        lines.append(f"|{t}|{r['selected'] or '父程序'} / {r['reason']}|{len(valid)}/{len(candidates)}|"
                     f"{sum(c['delta'] > 0 for c in valid)}|{r['engineer']['updated']}|"
                     f"{r['mentor']['learned']}|{row['correct']}|{u}|{v}|")
    lines += ["", f"入选程序在独立题上相对其父版本净提升 {result['improved']} 次，"
              f"持平 {result['unchanged']} 次，下降 {result['regressed']} 次。持平可能同时包含救回与回归。"]
    if kept and cfg.harness.mode == "recursive":
        lines.append(f"末轮前曾经救回的初始错题中，末版保留 "
                     f"{sum(rows[-1]['scores'][q] for q in kept)}/{len(kept)} 题。")
    if cfg.harness.mode == "reset":
        lines.append("Reset 每轮与初始程序比较。不同轮次入选的程序之间没有继承关系。")
    lines += ["", f"训练侧实际任务执行 {cost['tasks']} 次，Solver 请求 {cost['solver_calls']} 次，"
              f"Solver 输入 / 输出 token 为 {cost['solver_input_tokens']} / {cost['solver_tokens']}，"
              f"策略输入 / 输出 token 为 {cost['policy_input_tokens']} / {cost['policy_output_tokens']}。",
              f"独立回放执行 {report['executions']} 次，Solver 请求 {report['calls']} 次，"
              f"输出 {report['tokens']} token。相同源码的独立评价只执行一次。", "",
              "逐题结果见 evaluation.json。此报告只描述本次运行，不能单独证明训练或选题策略有效。"]
    return "\n".join(lines)+"\n"
