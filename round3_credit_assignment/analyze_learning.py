"""Read-only audit, curves and matched-budget comparisons from completed runs."""
import json,csv,math,statistics,hashlib,itertools
from pathlib import Path
from estimators import credits,policy_values
OUT=Path(__file__).resolve().parent;ROOT=OUT.parent
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def same(a,b):
    if isinstance(a,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):return abs(a-b)<1e-12
    return a==b
def area(points,x,end):
    pairs=[]
    for i,p in enumerate(points):
        a,b=p[x],p["J"]
        if a<=end:pairs.append((a,b))
        elif points[i-1][x]<end:
            last=points[i-1];pairs.append((end,last["J"]+(b-last["J"])*(end-last[x])/(a-last[x])));break
    assert pairs[-1][0]==end
    return sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(pairs,pairs[1:]))/end
manifest=[]
for p in sorted(OUT.glob("manifest_seed*.json")):manifest+=json.loads(p.read_text())
rows=[];curves={};configs={};audits=[];inventory=[]
for run in manifest:
    f=OUT/"runs"/f"seed{run['seed']}"/f"{run['arm']}_{run['kind']}"
    config=json.loads((f/"config.json").read_text());steps=lines(f/"steps.jsonl");curve=lines(f/"curve.jsonl")
    assert len(steps)==run["groups"]==run["optimizer_updates"]
    assert config["K"]==1 and config["clip"] is None and config["beta"]==0
    assert abs(config["initial"]["J"]-.07467462021197377)<1e-5
    count=0
    for step,s in zip(steps,config["schedule"]):
        assert list(s)==step["state"] and step["cuda"]
        expected=credits(tuple(s),step["actions"],run["method"],step["selected_J"])
        for k,v in expected.items():assert same(step[k],v),(f,step["group"],k)
        count+=expected["conditions"];assert step["conditions_total"]==count
        loss=-sum(step["sampling_log_probabilities"][j][a[j]]*w[j] for a,w in zip(step["actions"],step["weights"]) for j in (0,1))/4
        assert abs(loss-step["loss"])<2e-6
        assert step["logit_gradient_error"]<4e-7 and step["clipped_gradient_norm"]<=1.00001
        assert all(math.isfinite(step[k]) for k in ("loss","raw_gradient_norm","clipped_gradient_norm","wall_seconds"))
    assert count==run["conditions"] and len(curve)==1+run["groups"]//4
    for p in curve:
        values=policy_values([s["probabilities"] for s in p["states"]]);assert abs(values["J"]-p["J"])<1e-12
        assert p["conditions"]==p["group"]*{"O":4,"S":8,"F":12}[run["method"]]
    for p in (f/"adapter").glob("*"):
        if p.is_file():inventory.append({"path":str(p.relative_to(ROOT)),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
    assert (f/"adapter/adapter_model.safetensors").is_file()
    env=json.loads((OUT/f"environment_seed{run['seed']}.json").read_text())
    assert hashlib.sha256((ROOT/"harness_rsi_round3_credit.py").read_bytes()).hexdigest()==env["source_sha256"]
    assert hashlib.sha256((OUT/"estimators.py").read_bytes()).hexdigest()==env["estimator_sha256"]
    audits.append({"seed":run["seed"],"arm":run["arm"],"kind":run["kind"],"status":"PASS"})
    if run["kind"]=="main":
        key=run["seed"],run["arm"];curves[key]=curve;configs[key]=config
        rows.append({"seed":run["seed"],"arm":run["arm"],"updates":run["optimizer_updates"],"conditions":count,"initial_J":run["initial_J"],"final_J":run["final"]["J"],"delta_J":run["final"]["J"]-run["initial_J"],"nAUC_full":area(curve,"conditions",count),"seconds":curve[-1]["wall_seconds"],"entropy":run["final"]["mean_entropy_bits"],"wrong_mass":run["final"]["wrong_confidence_mass"],"allocated_GiB":run["peak_allocated_bytes"]/2**30,"reserved_GiB":run["peak_reserved_bytes"]/2**30})
seeds=sorted(s for s in {r["seed"] for r in rows} if sum(r["seed"]==s for r in rows)==5)
for s in seeds:
    cc=[configs[s,a] for a in ("O48","S48","F48","O144","S72")]
    assert len({c["initial_adapter_hash"] for c in cc})==1
    assert all(c["schedule"]==cc[3]["schedule"][:len(c["schedule"])] for c in cc)
paired=[]
for s in seeds:
    for pos,neg,label in (("F48","O48","equal48updates_F-O"),("F48","S48","equal48updates_F-S"),("F48","O144","equal576conditions_F-O"),("F48","S72","equal576conditions_F-S")):
        a,b=curves[s,pos],curves[s,neg];end=min(a[-1]["conditions"],b[-1]["conditions"])
        paired.append({"seed":s,"contrast":label,"common_conditions":end,"delta_final_J":a[-1]["J"]-b[-1]["J"],"delta_common_nAUC":area(a,"conditions",end)-area(b,"conditions",end)})
with (OUT/"learning_results.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (OUT/"state_probabilities.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["seed","arm","group","x","y","q0","q1","H0","H1","state_J"])
    for (s,a),curve in curves.items():
        for p in curve:
            for v in p["states"]:w.writerow([s,a,p["group"],*v["state"],v["q0"],v["q1"],*v["entropy_bits"],v["expected_reward"]])
(OUT/"paired_results.json").write_text(json.dumps(paired,indent=2));(OUT/"adapter_inventory.json").write_text(json.dumps(inventory,indent=2))
preservation=json.loads((OUT/"history_after.json").read_text());assert preservation["unchanged"]
interruption=json.loads((OUT/"INTERRUPTION_STATUS.json").read_text()) if (OUT/"INTERRUPTION_STATUS.json").exists() else None
(OUT/"AUDIT.json").write_text(json.dumps({"status":"PASS_FOR_COMPLETED_RUNS_WITH_PARTIAL_EXECUTION_DISCLOSED","completed_runs":audits,"complete_seeds":seeds,"history_unchanged":True,"historical_files":len(json.loads((OUT/"history_before.json").read_text())),"stage_A":json.loads((OUT/"STAGE_A_GATE.json").read_text()),"optimizer_updates":sum(r["optimizer_updates"] for r in manifest),"evaluator_conditions":sum(r["conditions"] for r in manifest),"separate_monitor_reward_enumerations":sum(16*(1+r["groups"]//4) for r in manifest),"interruption":interruption},indent=2))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
colors={"O48":"#009E73","S48":"#D55E00","F48":"#0072B2","O144":"#009E73","S72":"#D55E00"}
for tag,arms in (("equal_updates",("O48","S48","F48")),("equal_budget",("O144","S72","F48"))):
    fig,axes=plt.subplots(1,3,figsize=(15,4.4))
    for ax,x,label in zip(axes,("conditions","optimizer_updates","wall_seconds"),("Evaluator conditions","Optimizer updates","Training + monitoring seconds")):
        for arm in arms:
            data=[curves[s,arm] for s in seeds]
            for c in data:ax.plot([p[x] for p in c],[p["J"] for p in c],color=colors[arm],alpha=.8 if x=="wall_seconds" else .2,lw=1.4 if x=="wall_seconds" else .8)
            if x!="wall_seconds":ax.plot([p[x] for p in data[0]],[statistics.mean(c[i]["J"] for c in data) for i in range(len(data[0]))],color=colors[arm],label=arm,lw=2)
            else:ax.plot([],[],color=colors[arm],label=arm)
        ax.axhline(.07467462021197377,color="black",lw=.8,ls="--");ax.set_xlabel(label);ax.set_ylabel("Exact J");ax.grid(alpha=.2);ax.legend()
    fig.suptitle(f"{tag.replace('_',' ')} — {len(seeds)} seeds; faint=individual, bold=mean (no time interpolation in plot)")
    fig.tight_layout();fig.savefig(OUT/f"{tag}.png",dpi=180);fig.savefig(OUT/f"{tag}.svg");plt.close(fig)
L=["# 第三轮学习与等预算对照", "",f"完整配对seeds={seeds}。全部完成产物{len(manifest)}次；不完整seed不混入配对均值，原始失败/部分日志保留。Stage A及GPU检查通过后按预设运行，无调参。", "", "## 全部主实验", "", "| seed | 臂 | updates | conditions | initial J | final J | ΔJ | 自身预算nAUC | 秒 | 熵bits | allocated/reserved GiB |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
for r in rows:L.append(f"| {r['seed']} | {r['arm']} | {r['updates']} | {r['conditions']} | {r['initial_J']:.6f} | {r['final_J']:.6f} | {r['delta_J']:+.6f} | {r['nAUC_full']:.6f} | {r['seconds']:.1f} | {r['entropy']:.6f} | {r['allocated_GiB']:.3f}/{r['reserved_GiB']:.3f} |")
L += ["", "自身区间nAUC不能跨不同终点直接排名。以下配对AUC仅在两条曲线实际共同区间做分段线性梯形积分，无外推。equal48updates比较的终点J为同更新，不是同条件；其AUC共同区间O/F为192、S/F为384。equal576conditions比较才是576条件区间。", "", "## 逐seed配对差：F减对照", "", "| seed | 对比 | 共同条件区间终点 | Δfinal J | Δcommon nAUC |", "|---:|---|---:|---:|---:|"]
for r in paired:L.append(f"| {r['seed']} | {r['contrast']} | {r['common_conditions']} | {r['delta_final_J']:+.6f} | {r['delta_common_nAUC']:+.6f} |")
L += ["", "## 三种方法共同区间汇总", "", "| 控制组 | 横轴 | 共同终点规则 | 各seed的共同终点 | O nAUC均值 | S nAUC均值 | F nAUC均值 |", "|---|---|---|---|---:|---:|---:|"]
common=[]
for label,arms in (("equal_updates",("O48","S48","F48")),("equal_budget",("O144","S72","F48"))):
    for x in ("conditions","optimizer_updates","wall_seconds"):
        vals={a:[] for a in arms};ends=[]
        for s in seeds:
            end=min(curves[s,a][-1][x] for a in arms);ends.append(end)
            for a in arms:vals[a].append(area(curves[s,a],x,end))
        means=[statistics.mean(vals[a]) for a in arms]
        common.append({"control":label,"axis":x,"endpoints":ends,"values":vals})
        L.append(f"| {label} | {x} | 每seed取三臂实际共同终点 | {', '.join(f'{v:.2f}' for v in ends)} | {means[0]:.6f} | {means[1]:.6f} | {means[2]:.6f} |")
(OUT/"common_interval_auc.json").write_text(json.dumps(common,indent=2))
L += ["", "wall-time AUC每seed的共同时间长度不同，是描述性效率读数，不是完全匹配GPU计算；监控间隔之间采用预设线性插值。O144/S72与短臂复用相同初始化及随机流，不能当作额外独立seed。SDPA backward非确定性仍限制位级复现。完整逐state、逐checkpoint q与entropy见state_probabilities.csv。", "", "![Equal updates](D:/Proj/harness-rsi/round3_credit_assignment/equal_updates.png)", "", "![Equal budget](D:/Proj/harness-rsi/round3_credit_assignment/equal_budget.png)", "", "## 边界", "", "等步数与等评价预算必须同时解释；便宜的合成reward不是真实API成本。无付费API、真实Harness、GRPO附加臂、模型扩大或参数搜索。历史全部哈希保留检查见AUDIT.json。数学方差不能直接等同共享LoRA参数方差；最终机制判断见RESEARCH_CONCLUSION.md。"]
if interruption:
    L[2:2]=["**中断披露：seed43 O48仅保存46/48步，无最终adapter/summary/退出码；seed44未启动。没有重训，部分轨迹不加入配对结果。只有seed42完整，不能支持跨seed稳定性或显著性主张。详见INTERRUPTION_STATUS.json与RESEARCH_CONCLUSION.md。**",""]
(OUT/"LEARNING_COMPARISON.md").write_text("\n".join(L)+"\n",encoding="utf-8")
print("AUDIT PASS",len(manifest),"runs; seeds",seeds)
print(json.dumps(paired,indent=2))
