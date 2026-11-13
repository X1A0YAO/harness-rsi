import json,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parent
partial=OUT/"runs/seed43/O48_main"
steps=[json.loads(s) for s in (partial/"steps.jsonl").read_text().splitlines()]
curve=[json.loads(s) for s in (partial/"curve.jsonl").read_text().splitlines()]
assert len(steps)==46 and not (partial/"summary.json").exists() and not (partial/"adapter").exists()
status={"execution":"STOPPED_AFTER_USER_INTERRUPTION","complete_seed":42,"complete_smoke_runs":3,"complete_main_runs":5,
    "partial_seed":43,"partial_arm":"O48","observed_partial_updates":len(steps),"observed_partial_training_conditions":steps[-1]["conditions_total"],
    "last_partial_monitor_group":curve[-1]["group"],"last_partial_monitor_J":curve[-1]["J"],
    "partial_monitor_reward_enumerations":16*len(curve),"partial_python_exit_code":None,
    "seed44_started":False,"retraining_attempts":0,"reason_not_resumed":"no live process/checkpoint+optimizer state; task requires stopping on incomplete run, no silent rerun",
    "all_observed_updates_including_partial":372+len(steps),"all_observed_training_conditions_including_partial":2400+steps[-1]["conditions_total"],
    "partial_files_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in partial.glob("*") if p.is_file()}}
(OUT/"INTERRUPTION_STATUS.json").write_text(json.dumps(status,indent=2))
exact=json.loads((OUT/"gradient_exact.json").read_text())
table=["", "## 状态选择方差与8维总体误差", "", "8维坐标逐state独立，随机state只激活对应的两个坐标；总体梯度为各state梯度嵌入后除以4。total trace=平均条件trace+状态选择trace。8维MSE包括两者，不误称为纯动作采样噪声。", "", "| 策略 | 方法 | 平均条件trace | 状态选择trace | 随机state总trace | 8维bias² | 8维MSE |", "|---|---|---:|---:|---:|---:|---:|"]
for a in exact["uniform_aggregates"]:
    rr=[r for r in exact["per_state"] if r["policy"]==a["policy"] and r["method"]==a["method"]]
    mean8=[v/4 for r in rr for v in r["mean"]]
    bias=sum((x-y)**2 for x,y in zip(mean8,a["policy_table_oracle_8d"]))
    a.update(expected_gradient_8d=mean8,squared_bias_8d=bias,MSE_random_state_8d=a["random_state_trace_8d"]+bias,
             conditional_MSE_mean=sum(r["MSE"] for r in rr)/4)
    assert bias<1e-24
    table.append(f"| {a['policy']} | {a['method']} | {a['within_state_trace_mean']:.8f} | {a['state_selection_trace_8d']:.8f} | {a['random_state_trace_8d']:.8f} | {bias:.2e} | {a['MSE_random_state_8d']:.8f} |")
(OUT/"gradient_exact.json").write_text(json.dumps(exact,indent=2))
report=OUT/"GRADIENT_ORACLE_REPORT.md";text=report.read_text(encoding="utf-8").split("\n## 状态选择方差与8维总体误差")[0]
report.write_text(text+"\n".join(table)+"\n",encoding="utf-8")
sources=[ROOT/"harness_rsi_round3_credit.py",OUT/"estimators.py",OUT/"gradient_oracle.py",OUT/"analyze_learning.py",OUT/"finalize_metadata.py",OUT/"launch.sh",OUT/"TRAINING_DEPENDENCIES.txt",OUT/"PLOTTING_DEPENDENCIES.txt"]
(OUT/"CODE_AND_DEPENDENCY_HASHES.json").write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2))
print(json.dumps(status,indent=2))
