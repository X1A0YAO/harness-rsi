"""Audit fixed-budget pilot and create tables/figures; never trains or loads a model."""
import csv,hashlib,itertools,json,math,statistics,struct,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));import harness_rsi_4060_smoke as base
assert (OUT/"driver.exit_code").exists(),"Wait for experiment to end"
manifest=json.loads((OUT/"run_manifest.json").read_text())
if (OUT/"recovery_manifest_seed44.json").exists():
    manifest+=json.loads((OUT/"recovery_manifest_seed44.json").read_text())
(OUT/"all_runs_manifest.json").write_text(json.dumps(manifest,indent=2))
reference=json.loads((OUT/"reference_cache.json").read_text())
environment=json.loads((OUT/"environment.json").read_text())
recovery_exit=(OUT/"recovery_seed44.exit_code").read_text().strip() if (OUT/"recovery_seed44.exit_code").exists() else "未执行/未结束"
if not recovery_exit:recovery_exit="未捕获：启动器退出码采集缺陷；wrapper返回1，不能推定Python退出码"
assert hashlib.sha256((ROOT/"harness_rsi_ppo_kl_pilot.py").read_bytes()).hexdigest()==environment["source_sha256"]
all_main=[r for r in manifest if r["kind"]=="main"]
complete_seeds=sorted(s for s in {r["seed"] for r in all_main}
    if {r["arm"] for r in all_main if r["seed"]==s}=={"S0","S1","S2","S3","O0","O3"})
main=[r for r in all_main if r["seed"] in complete_seeds]
records={};curves={};audit=[];action_counts=[];adapter_artifacts=[]
def readlines(path):return [json.loads(line) for line in path.read_text().splitlines()]
def finite(x):
    if isinstance(x,float):assert math.isfinite(x)
    elif isinstance(x,dict):
        for v in x.values():finite(v)
    elif isinstance(x,list):
        for v in x:finite(v)
def auc(points,key="J",end=None):
    p=[(r["executor_conditions"],r[key]) for r in points]
    if end is not None:
        q=[]
        for i,(x,y) in enumerate(p):
            if x<=end:q.append((x,y))
            elif p[i-1][0]<end:
                a,b=p[i-1];q.append((end,b+(y-b)*(end-a)/(x-a)));break
        p=q
    return sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(p,p[1:]))
for run in manifest:
    folder=OUT/"runs"/f"seed{run['seed']}"/f"{run['arm']}_{run['kind']}"
    config=json.loads((folder/"config.json").read_text());epochs=readlines(folder/"epochs.jsonl")
    assert config["K"]==4 and config["G"]==4 and config["revision"]==environment["revision"]
    for name in ("adapter_config.json","adapter_model.safetensors"):
        p=folder/"adapter"/name
        assert p.is_file() and p.stat().st_size>0
        adapter_artifacts.append({"path":str(p.relative_to(ROOT)),"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
    rollouts=readlines(folder/"rollouts.jsonl");curve=readlines(folder/"curve.jsonl")
    finite([run,config,epochs,rollouts,curve])
    assert len(epochs)==run["groups"]*4==run["optimizer_updates"]
    assert len(rollouts)==run["groups"]
    s=run["arm"].startswith("S");per_group=8 if s else 4
    assert run["executor_conditions"]==run["groups"]*per_group
    assert config["reference_hash"]==reference["hash"]==run["reference_hash"]
    previous=config["initial"]
    for rollout in rollouts:
        g=rollout["group"];adv=rollout["advantages"];mask=rollout["active_mask"]
        returns=[base.reward(tuple(rollout["state"]),tuple(a)) for a in rollout["bundles"]]
        assert all(abs(a-b)<1e-12 for a,b in zip(returns,rollout["returns"]))
        raw=struct.pack("<8f",*(v for row in rollout["old_logp"] for v in row))
        assert hashlib.sha256(raw).hexdigest()==rollout["old_logp_hash"]
        if s:
            assert len(rollout["selected_deletion_indices"])==4
            for i,bundle in enumerate(rollout["bundles"]):
                j=rollout["selected_deletion_indices"][i];deleted=list(bundle);deleted[j]=None
                expected=2*(returns[i]-base.reward(tuple(rollout["state"]),tuple(deleted)))
                assert mask[i][j] and sum(mask[i])==1 and abs(adv[i][j]-expected)<1e-6 and adv[i][1-j]==0
        else:
            m=statistics.mean(returns);sd=math.sqrt(statistics.pvariance(returns))
            assert all(abs(adv[i][j]-(returns[i]-m)/(sd+1e-6))<1e-6 for i in range(4) for j in range(2))
        group_epochs=epochs[(g-1)*4:g*4]
        counts={f"component{j}_action{a}":sum(bundle[j]==a for bundle in rollout["bundles"]) for j in (0,1) for a in (0,1)}
        deletion_counts={f"deleted_component{j}":rollout["selected_deletion_indices"].count(j) for j in (0,1)}
        for e in group_epochs:
            action_counts.append({"seed":run["seed"],"arm":run["arm"],"kind":run["kind"],"group":g,"epoch":e["epoch"],
                "x":rollout["state"][0],"y":rollout["state"][1],**counts,**deletion_counts,"executor_conditions":e["executor_conditions"]})
        assert all(e["executor_conditions"]==g*per_group and e["old_logp_hash"]==rollout["old_logp_hash"] for e in group_epochs)
        for e in group_epochs:
            assert e["old_cache_detached"] and e["reference_detached_unchanged"] and e["rollouts_reused_no_new_conditions"]
            assert e["clipped_gradient_norm"]<=1.00001 and not e["nonfinite"]
            if e["epoch"]==1:
                assert e["first_epoch_clip_agreement"]["loss_difference"]==0
                assert e["first_epoch_clip_agreement"]["max_logit_gradient_difference"]==0
            state_values=e["post_step_policy"]["states"]
            assert abs(sum(.7*(r["q0"]+r["q1"])-.7+.25*r["q0"]*r["q1"] for r in state_values)/4-e["post_step_policy"]["J"])<1e-12
            # Independent replay of loss/ratio/analytic KL from the prior saved policy.
            state_id=2*rollout["state"][0]+rollout["state"][1]
            current=previous["log_probabilities"][state_id]
            rho=[[math.exp(current[j][a[j]]-rollout["old_logp"][i][j]) for j in (0,1)] for i,a in enumerate(rollout["bundles"])]
            eps=config["clip_epsilon"]
            pg=-sum(min(rho[i][j]*adv[i][j],min(max(rho[i][j],1-eps),1+eps)*adv[i][j]) if eps is not None else rho[i][j]*adv[i][j] for i in range(4) for j in range(2))/4
            local_kl=sum(math.exp(current[j][a])*(current[j][a]-reference["log_probabilities"][state_id][j][a]) for j in (0,1) for a in (0,1))/2
            assert abs(pg-e["policy_loss"])<2e-5
            assert abs(local_kl-e["KL_local_pre_step_nats"])<2e-5
            assert abs(pg+config["beta"]*local_kl-e["total_loss"])<2e-5
            active_rhos=[rho[i][j] for i in range(4) for j in (0,1) if mask[i][j]]
            signed=sum((adv[i][j]>0 and rho[i][j]>1.2) or (adv[i][j]<0 and rho[i][j]<.8) for i in range(4) for j in (0,1) if mask[i][j])/len(active_rhos)
            assert abs(signed-e["pre_step_ratios"]["potential_signed_clip_fraction"])<1e-7
            assert abs((signed if eps is not None else 0)-e["pre_step_ratios"]["effective_objective_clipped_fraction"])<1e-7
            post=e["post_step_policy"]["log_probabilities"]
            global_kl=sum(math.exp(post[s][j][a])*(post[s][j][a]-reference["log_probabilities"][s][j][a]) for s in range(4) for j in (0,1) for a in (0,1))/8
            assert abs(global_kl-e["post_step_policy"]["KL_uniform_nats"])<2e-5
            logp=e["post_step_policy"]["log_probabilities"][2*rollout["state"][0]+rollout["state"][1]]
            ratios=[math.exp(logp[j][a[j]]-rollout["old_logp"][i][j]) for i,a in enumerate(rollout["bundles"]) for j in range(2) if mask[i][j]]
            assert abs(min(ratios)-e["post_step_ratios"]["ratio_min"])<2e-5
            assert abs(max(ratios)-e["post_step_ratios"]["ratio_max"])<2e-5
            previous=e["post_step_policy"]
    assert abs(auc(curve)-run["AUC_J_vs_conditions"])<1e-10
    if run["kind"]=="main":
        assert len(curve)==7 and sorted(config["schedule"]).count([0,0])==6
        assert all(config["schedule"].count(list(state))==6 for state in itertools.product((0,1),repeat=2))
        records[run["seed"],run["arm"]]=(run,config,epochs)
        curves[run["seed"],run["arm"]]=curve
    audit.append({"seed":run["seed"],"arm":run["arm"],"kind":run["kind"],"status":"PASS","epochs":len(epochs)})
assert len({(r["seed"],r["arm"],r["kind"]) for r in manifest})==len(manifest)
(OUT/"adapter_inventory.json").write_text(json.dumps(adapter_artifacts,indent=2))
seeds=complete_seeds
for seed in seeds:
    current=[records[seed,a][1] for a in ("S0","S1","S2","S3","O0","O3")]
    assert len({r["initial_adapter_hash"] for r in current})==1
    assert all(r["schedule"]==current[0]["schedule"] for r in current)
preservation=json.loads((OUT/"preservation_after.json").read_text());assert preservation["unchanged"]
summary_rows=[]
for run in main:
    c=curves[run["seed"],run["arm"]]
    summary_rows.append({"seed":run["seed"],"arm":run["arm"],"conditions":run["executor_conditions"],
        "final_J":run["final"]["J"],"nAUC":run["normalized_AUC"],"common96_nAUC":auc(c,end=96)/96,
        "final_KL":run["final"]["KL_uniform_nats"],"final_wrong_mass":run["final"]["wrong_confidence_mass"],
        "wrong_mass_budget_mean":auc(c,key="wrong_confidence_mass")/run["executor_conditions"],
        "final_entropy_bits":run["final"]["mean_entropy_bits"],"wrong80_count":run["final"]["confident_wrong_count_p_gt_0_8"],
        "effective_clip_epochs":run["effective_clip_epochs"],"effective_clip_fraction":run["effective_clip_fraction_mean"],
        "training_seconds":run["elapsed_training_seconds"],"peak_allocated_GiB":run["peak_allocated_bytes"]/2**30,
        "peak_reserved_GiB":run["peak_reserved_bytes"]/2**30})
with (OUT/"results.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(summary_rows[0]));w.writeheader();w.writerows(summary_rows)
with (OUT/"action_counts_by_epoch.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(action_counts[0]));w.writeheader();w.writerows(action_counts)
with (OUT/"final_state_probabilities.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["seed","arm","x","y","q0","q1","H0_bits","H1_bits","state_J"])
    for r in main:
        for v in r["final"]["states"]:w.writerow([r["seed"],r["arm"],*v["state"],v["q0"],v["q1"],*v["entropy_bits"],v["expected_reward"]])
with (OUT/"initial_state_probabilities.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["x","y","q0","q1","H0_bits","H1_bits","state_J"])
    for v in records[seeds[0],"S0"][1]["initial"]["states"]:
        w.writerow([*v["state"],v["q0"],v["q1"],*v["entropy_bits"],v["expected_reward"]])
effects=[]
for seed in seeds:
    rows={r["arm"]:r for r in summary_rows if r["seed"]==seed}
    for positive,negative,name in (("S1","S0","Clip"),("S2","S0","KL"),("S3","S0","Clip+KL"),("S3","S1","KL_given_Clip"),("S3","S2","Clip_given_KL")):
        effects.append({"seed":seed,"contrast":name,**{k:rows[positive][k]-rows[negative][k] for k in ("nAUC","final_J","final_KL","final_wrong_mass","wrong_mass_budget_mean")}})
    effects.append({"seed":seed,"contrast":"interaction_S3-S1-S2+S0",**{k:rows["S3"][k]-rows["S1"][k]-rows["S2"][k]+rows["S0"][k] for k in ("nAUC","final_J","final_KL","final_wrong_mass","wrong_mass_budget_mean")}})
(OUT/"paired_effects.json").write_text(json.dumps(effects,indent=2))
(OUT/"AUDIT.json").write_text(json.dumps({"status":"PASS","runs":audit,"preservation_unchanged":True,
    "adapter_files_verified":len(adapter_artifacts),
    "total_optimizer_updates":sum(r["optimizer_updates"] for r in manifest),
    "total_evaluator_conditions":sum(r["executor_conditions"] for r in manifest)},indent=2))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
colors={"S0":"#555555","S1":"#0072B2","S2":"#E69F00","S3":"#D55E00","O0":"#009E73","O3":"#CC79A7"}
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
def draw(ax,key,label,xkey="executor_conditions"):
    for arm in colors:
        data=[curves[s,arm] for s in seeds]
        for points in data:ax.plot([p[xkey] for p in points],[p[key] for p in points],color=colors[arm],alpha=.2,lw=.8)
        ax.plot([p[xkey] for p in data[0]],[statistics.mean(points[i][key] for points in data) for i in range(7)],color=colors[arm],label=arm,marker="o",ms=3,lw=1.8)
    ax.set_xlabel("Synthetic evaluator conditions" if xkey=="executor_conditions" else "Optimizer updates")
    ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(ncol=3,fontsize=8)
fig,axes=plt.subplots(1,2,figsize=(12,4.5));draw(axes[0],"J","Exact uniform-state expected return J");draw(axes[1],"KL_uniform_nats","KL to frozen reference (nats)")
axes[0].axhline(reference["initial_J"],color="black",ls="--",lw=.8,label="initial")
fig.suptitle(f"Clip / KL stability pilot — {len(seeds)} seeds; faint lines=seeds, bold=mean")
fig.tight_layout();fig.savefig(OUT/"learning_curves.png",dpi=180);fig.savefig(OUT/"learning_curves.svg");plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4.5));draw(axes[0],"wrong_confidence_mass","Mean max(0, 0.5 - p(correct))");draw(axes[1],"mean_entropy_bits","Mean component entropy (bits)")
fig.suptitle("Wrong-action confidence and entropy — lower entropy alone is not improvement")
fig.tight_layout();fig.savefig(OUT/"confidence_curves.png",dpi=180);fig.savefig(OUT/"confidence_curves.svg");plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4.5));draw(ax,"J","Exact expected return J","optimizer_updates")
ax.axhline(reference["initial_J"],color="black",ls="--",lw=.8);fig.tight_layout();fig.savefig(OUT/"J_vs_optimizer_updates.png",dpi=180);fig.savefig(OUT/"J_vs_optimizer_updates.svg");plt.close(fig)

def avg(arm,key):return statistics.mean(r[key] for r in summary_rows if r["arm"]==arm)
L=["# S-CLOO PPO Clip / frozen-reference KL 稳定性消融", "",
   f"完整六臂配对 seeds {seeds}；完整主实验 {len(all_main)} 次，其中配对汇总使用 {len(main)} 次，另有 S0/S3 各两组 rollout 的 smoke。全部保持24组、K=4、96优化更新；S臂192条件、O臂96条件。只含四状态合成环境，不是实际 Harness 优化。", "",
   "**执行异常：** 原driver在完成seed42/43后、加载seed44的FP32准备阶段发生一次CUDA OOM，未发生seed44更新。原driver.log/FAILURE_TRACEBACK.log/driver.exit_code保留。随后仅尝试一次fresh-process + expandable_segments allocator恢复seed44，训练超参数、原代码和reference均未改变；详见RECOVERY_PLAN.json和recovery_seed44.log。若恢复再失败则停止，不补跑、更换模型或改变训练规模。",
   f"原driver退出码 {(OUT/'driver.exit_code').read_text().strip()}；恢复退出码 {recovery_exit}。补跑是否完成以六份summary、adapter、逐epoch日志与最终完成标记核验，不把空退出码记录改成0。见recovery_launcher_observed.txt。如果某seed未完成六臂，则不混入配对均值；全部已完成及失败/部分日志均保留。", "",
   "数学与实现：见 METHOD.md、unit_tests.json、GPU_GATE.json、AUDIT.json。旧策略 logp/动作/credit 在每组四个 epoch 内冻结，reference 为固定初始八个分布；KL 正向是 current || reference，单位 nats，作用于两个组件的完整受限二值分布。没有第二份 reference 大模型。所有第一轮资产哈希保持不变。", "",
   "## 主读数", "",
   "nAUC 是实际预算区间下梯形 AUC/B。S 臂区间[0,192]，O 臂[0,96]，跨两类不能直接作为同预算比较；common96 列是共同[0,96]的分段线性曲线 AUC/96，监控间隔和更新数仍不同。三种子仅作描述。", "",
   "| 臂 | 条件数 | nAUC mean | final J mean | KL mean | wrong mass mean | 有效clip epoch合计 |",
   "|---|---:|---:|---:|---:|---:|---:|"]
for arm in colors:
    L.append(f"| {arm} | {192 if arm.startswith('S') else 96} | {avg(arm,'nAUC'):.6f} | {avg(arm,'final_J'):.6f} | {avg(arm,'final_KL'):.6f} | {avg(arm,'final_wrong_mass'):.6f} | {sum(r['effective_clip_epochs'] for r in summary_rows if r['arm']==arm)} |")
L += ["", "## 逐 seed 结果", "", "| seed | 臂 | nAUC | final J | KL | wrong mass | 熵 bits | wrong>0.8 个数 | clip epochs | 时间秒 | allocated/reserved GiB |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
for r in summary_rows:
    L.append(f"| {r['seed']} | {r['arm']} | {r['nAUC']:.6f} | {r['final_J']:.6f} | {r['final_KL']:.6f} | {r['final_wrong_mass']:.6f} | {r['final_entropy_bits']:.6f} | {r['wrong80_count']} | {r['effective_clip_epochs']}/96 | {r['training_seconds']:.1f} | {r['peak_allocated_GiB']:.3f}/{r['peak_reserved_GiB']:.3f} |")
L += ["", "## 裁剪是否真正激活", "", "范围为同组 epoch2–4 的 pre-step ratio（已经过第一次优化），fraction为全部96 epoch的active action平均；effective按advantage符号，off臂始终为0。", "",
      "| seed | 臂 | 更新后 ratio min/max | 真正clip的epoch | effective action % |", "|---:|---|---|---:|---:|"]
for r in main:
    if r["arm"] in ("S1","S3","O3"):
        L.append(f"| {r['seed']} | {r['arm']} | {r['post_first_epoch_ratio_min']:.5f}/{r['post_first_epoch_ratio_max']:.5f} | {r['effective_clip_epochs']}/96 | {100*r['effective_clip_fraction_mean']:.4f} |")
L += ["", "## 受控配对效应", "", "正 ΔnAUC/ΔJ 表示收益更高；负 ΔKL 表示受限分布漂移更小；负 Δwrong mass 表示错误自信更少。相互独立的这些结论不能互相代替。", "", "| 对比 | ΔnAUC mean | Δfinal J mean | ΔKL mean | Δwrong mass mean | nAUC更高seed数 |", "|---|---:|---:|---:|---:|---:|"]
for name in dict.fromkeys(r["contrast"] for r in effects):
    e=[r for r in effects if r["contrast"]==name]
    L.append(f"| {name} | {statistics.mean(r['nAUC'] for r in e):+.6f} | {statistics.mean(r['final_J'] for r in e):+.6f} | {statistics.mean(r['final_KL'] for r in e):+.6f} | {statistics.mean(r['final_wrong_mass'] for r in e):+.6f} | {sum(r['nAUC']>0 for r in e)}/{len(e)} |")
L += ["", "## S3 / O3：共同预算的描述性对照", "", "| seed | S3 common96 nAUC | O3 common96 nAUC | 差值 |", "|---:|---:|---:|---:|"]
for s in seeds:
    a=next(r for r in summary_rows if r['seed']==s and r['arm']=='S3');b=next(r for r in summary_rows if r['seed']==s and r['arm']=='O3')
    L.append(f"| {s} | {a['common96_nAUC']:.6f} | {b['common96_nAUC']:.6f} | {a['common96_nAUC']-b['common96_nAUC']:+.6f} |")
L += ["", "S3 在该共同预算仅到第12组/48优化更新，O3到第24组/96更新；advantage归一化、稀疏性、监控网格亦不同，不是算法普遍优越性的确认性检验。", "",
    "## 学习曲线", "", "细线为各 seed，粗线为均值，无确认性置信区间。O臂曲线在96条件停止，未外推到192。初始值虚线仅作基准。", "",
    "![J and KL](D:/Proj/harness-rsi/round2_ppo_kl_pilot/learning_curves.png)", "",
    "![Confidence and entropy](D:/Proj/harness-rsi/round2_ppo_kl_pilot/confidence_curves.png)", "",
    "![J by optimizer updates](D:/Proj/harness-rsi/round2_ppo_kl_pilot/J_vs_optimizer_updates.png)", "",
    "图像链接使用用户在已授权协调聊天确认的最终目录 D:/Proj/harness-rsi。实验实际执行于旧目录 D:/Proj/harness-rsi-survey；训练、绘图与报告结束后才由侧聊天整理。历史命令/日志中的旧绝对路径保持原样，另以迁移记录映射到新位置。", "",
    "## 限制与文件", "",
    "- 裁剪有效性按 advantage 符号计算；ratio越界不是同一指标。pre_step记录用于该次loss，post_step记录用于更新后状态；epoch2及以后才是同组第一次更新后的ratio。", 
    "- Clip不保证所有ratio留在区间内；KL仅正则当前采样state的两组件分布，uniform-state KL为监控。这里不是全词表LM KL，也不保证J提高。",
    "- 相比第一轮，K=4和balanced round-robin均是任务书规定变化；不能把跨轮提升归因给Clip/KL。",
    "- 原SDPA非确定性backward、checkpoint no-input-grad、offline PEFT config警告保留在driver.log；不保证位级训练复现。参数初始化、schedule、旧cache与reference已做明确核验。",
    "- seed44恢复的唯一运行环境变化是进程隔离与CUDA allocator设置；所有六臂一致使用它。未证明OOM原因就是碎片化，不能把恢复成功单独归功于该flag。",
    "- 没有逐参数梯度向量或AdamW参数步长记录，不能仅用范数或曲线推断梯度方差的因果变化。",
    "- 全部逐epoch J、每state q/entropy、ratio、signed clip、KL、raw/clipped norm及time/memory见runs/*/*/epochs.jsonl；rollouts与cache见rollouts.jsonl；final_state_probabilities.csv保留全部最终状态。",
    "- AUC/配对效果见results.csv、paired_effects.json；原资产保护见preservation_before/after.json；所有最终adapter仅保存在本地新目录。",
    "- 没有调epsilon、beta、K、lr或增加任务/模型规模；人工核对后的解释保存在REVIEWED_FINDINGS.md，并合入本报告。"]
if (OUT/"REVIEWED_FINDINGS.md").exists():
    L[2:2]=[(OUT/"REVIEWED_FINDINGS.md").read_text(encoding="utf-8"),""]
(OUT/"COMPARISON.md").write_text("\n".join(L)+"\n",encoding="utf-8")
print("AUDIT PASS",len(manifest),"runs",len(main),"main",seeds)
print("AGGREGATES",json.dumps({a:{k:avg(a,k) for k in ('nAUC','final_J','final_KL','final_wrong_mass')} for a in colors},indent=2))
