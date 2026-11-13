"""Exact finite-support logit-space estimator audit and seeded Monte Carlo; no Torch."""
import csv,hashlib,itertools,json,math,statistics
from pathlib import Path
import numpy as np
from estimators import STATES,ACTIONS,credits,oracle,policy_values,reward,targets
OUT=Path(__file__).resolve().parent;ROOT=OUT.parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def distribution(state,p):
    groups=list(itertools.product(range(4),repeat=4))
    bp=np.array([p[0][a]*p[1][b] for a,b in ACTIONS])
    weights=np.array([math.prod(bp[k] for k in group) for group in groups])
    configs=list(itertools.product((0,1),repeat=4));est={"O":[],"F":[],"S":[]}
    conditional_extra=[]
    for group in groups:
        bundles=[ACTIONS[k] for k in group];scores=np.array(bundles)-np.array([p[0][1],p[1][1]])
        for method in ("O","F"):
            w=np.array(credits(state,bundles,method)["weights"])
            est[method].append((scores*w).sum(0)/4)
        full=np.array(credits(state,bundles,"F")["weights"])*scores
        sparse=[]
        for selected in configs:
            w=np.array(credits(state,bundles,"S",selected)["weights"])
            sparse.append((scores*w).sum(0)/4)
        assert np.max(np.abs(np.mean(sparse,axis=0)-est["F"][-1]))<1e-14
        est["S"].extend(sparse)
        # Conditional deletion-index covariance, given all four parent bundles.
        v=np.stack((full[:,0],-full[:,1]),axis=1)
        conditional_extra.append(v.T@v/16)
    return {k:(np.asarray(v),np.repeat(weights/16,16) if k=="S" else weights) for k,v in est.items()},bp,np.einsum("i,ijk->jk",weights,conditional_extra)

def moments(g,w,true):
    assert abs(w.sum()-1)<1e-12
    mean=w@g;center=g-mean;cov=(center*w[:,None]).T@center
    bias=float(np.square(mean-true).sum());var=float(np.trace(cov))
    norm=np.linalg.norm(g,axis=1);tn=np.linalg.norm(true)
    cosine=np.divide(g@true,norm*tn,out=np.zeros_like(norm),where=norm*tn>1e-14)
    assert np.max(np.abs(mean-true))<1e-12
    assert np.linalg.eigvalsh(cov).min()>-1e-12
    return {"mean":mean.tolist(),"oracle":true.tolist(),"covariance":cov.tolist(),"trace_variance":var,
        "squared_bias":bias,"MSE":float(w@np.square(g-true).sum(1)),"mean_cosine":float(w@cosine),
        "zero_vector_probability":float(w[norm<=1e-14].sum())},cosine

def main():
    assert not (OUT/"gradient_exact.json").exists(),"Never overwrite an existing oracle run"
    configs=[];provenance=[]
    init=ROOT/"round2_ppo_kl_pilot/runs/seed42/S0_main/config.json"
    configs.append(("initial",[r["probabilities"] for r in json.loads(init.read_text())["initial"]["states"]]))
    provenance.append({"policy":"initial","cache":str(init.relative_to(ROOT)),"cache_sha256":sha(init),"origin":"saved initial complete policy; not a new model inference"})
    for seed in (42,43,44):
        for arm in ("S0","S3"):
            p=ROOT/f"round2_ppo_kl_pilot/runs/seed{seed}/{arm}_main/summary.json"
            name=f"round2_{arm}_seed{seed}";data=json.loads(p.read_text())
            configs.append((name,[r["probabilities"] for r in data["final"]["states"]]))
            adapter=p.parent/"adapter/adapter_model.safetensors"
            provenance.append({"policy":name,"cache":str(p.relative_to(ROOT)),"cache_sha256":sha(p),
                "adapter":str(adapter.relative_to(ROOT)),"adapter_sha256":sha(adapter),"adapter_tensor_hash_in_training":data["final_adapter_hash"]})
    exact=[];mc=[];aggregates=[];max_fd=0.;counter=0
    for name,probabilities in configs:
        values=policy_values(probabilities);local={k:[] for k in ("O","F","S")};mus=[]
        for state,p in zip(STATES,probabilities):
            p=np.array(p,dtype=float);true=np.array(oracle(state,p));mus.append(true)
            assert np.max(abs(p.sum(1)-1))<1e-12
            z=np.log(p[:,1]/p[:,0])
            def jvalue(z):
                prob=1/(1+np.exp(-z))
                return sum(math.prod(prob[j] if a[j] else 1-prob[j] for j in (0,1))*reward(state,a) for a in ACTIONS)
            for j in (0,1):
                up=z.copy();dn=z.copy();up[j]+=1e-5;dn[j]-=1e-5
                fd=(jvalue(up)-jvalue(dn))/2e-5
                max_fd=max(max_fd,abs(fd-true[j]));assert abs(fd-true[j])<2e-10
            dist,bp,extra=distribution(state,p)
            for method,(g,w) in dist.items():
                result,cosine=moments(g,w,true);local[method].append(result)
                result={"policy":name,"state":state,"method":method,"configurations":len(w),**result,
                    "variance_times_conditions":result["trace_variance"]*{"O":4,"F":12,"S":8}[method]}
                exact.append(result)
                # IID draws of four parent bundles, followed by independent uniform deletion indices.
                rng=np.random.default_rng(20261113+counter);counter+=1;n=10000
                digits=rng.choice(4,size=(n,4),p=bp);idx=digits@np.array([64,16,4,1])
                if method=="S":idx=idx*16+rng.integers(16,size=n)
                sample=g[idx];mean=w@g;center=g-mean
                tests=[]
                for j in (0,1):tests.append((g[:,j],sample[:,j],f"mean{j}"))
                for j,k in itertools.product((0,1),repeat=2):tests.append((center[:,j]*center[:,k],(sample[:,j]-mean[j])*(sample[:,k]-mean[k]),f"cov{j}{k}_about_exact_mean"))
                tests.append((cosine,cosine[idx],"cosine"))
                errors=[]
                for population,observations,label in tests:
                    expected=w@population;se=math.sqrt(max(0.,float(w@np.square(population-expected)))/n)
                    err=abs(float(observations.mean())-expected);assert err<=6*se+1e-12,(name,state,method,label,err,se)
                    errors.append({"quantity":label,"error":err,"standard_error":se,"tolerance":6*se+1e-12})
                mc.append({"policy":name,"state":state,"method":method,"N":n,"seed":20261113+counter-1,"status":"PASS","checks":errors})
            covariance=lambda m:np.array(local[m][-1]["covariance"])
            assert np.max(abs(covariance("S")-covariance("F")-extra))<1e-13
            assert np.linalg.eigvalsh(covariance("S")-covariance("F")).min()>-1e-13
        mus=np.array(mus);mu2=mus.mean(0);mu8=mus.flatten()/4
        for method,rows in local.items():
            within=np.mean([r["covariance"] for r in rows],axis=0)
            state_cov=(mus-mu2).T@(mus-mu2)/4
            # Actual state-specific coordinates form an eight-dimensional policy table.
            cov8=np.zeros((8,8))
            for s,r in enumerate(rows):cov8[2*s:2*s+2,2*s:2*s+2]=(np.array(r["covariance"])+np.outer(mus[s],mus[s]))/4
            cov8-=np.outer(mu8,mu8)
            aggregates.append({"policy":name,"method":method,"J":values["J"],"mean_component_axis_oracle":mu2.tolist(),
                "within_state_covariance_mean":within.tolist(),"within_state_trace_mean":float(np.trace(within)),
                "between_state_covariance_component_axes":state_cov.tolist(),"random_state_covariance_component_axes":(within+state_cov).tolist(),
                "policy_table_oracle_8d":mu8.tolist(),"random_state_covariance_8d":cov8.tolist(),
                "random_state_trace_8d":float(np.trace(cov8)),"state_selection_trace_8d":float(np.mean(np.square(mus).sum(1))-np.square(mu8).sum()),
                "balanced_four_state_average_trace_8d":float(np.trace(within)/4),
                "mean_conditional_cosine":statistics.mean(r["mean_cosine"] for r in rows),
                "variance_times_conditions":float(np.trace(within))*{"O":4,"F":12,"S":8}[method]})
    (OUT/"policy_points.json").write_text(json.dumps({"provenance":provenance,"policies":dict(configs)},indent=2))
    (OUT/"gradient_exact.json").write_text(json.dumps({"per_state":exact,"uniform_aggregates":aggregates},indent=2))
    (OUT/"gradient_mc.json").write_text(json.dumps(mc,indent=2))
    checks={"status":"PASS","fixed_policy_points":len(configs),"state_policy_points":len(configs)*4,"MC_samples_per_state_method":10000,
        "MC_total_estimates":len(mc)*10000,"MC_tolerance":"6 exact-distribution standard errors + 1e-12, mean/covariance moments/cosine; fixed seed, no retries",
        "max_finite_difference_error":max_fd,"max_oracle_mean_error":max(max(abs(a-b) for a,b in zip(r["mean"],r["oracle"])) for r in exact),
        "conditional_sparse_mean_equals_full_all_groups":True,"cov_sparse_equals_cov_full_plus_deletion_variance":True,
        "zero_cosine_rule":"norm <= 1e-14 maps cosine to 0; oracle-zero would also map to 0; report zero-vector probability"}
    (OUT/"STAGE_A_GATE.json").write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2),flush=True)
    plot_report(exact,aggregates,checks)

def plot_report(exact,agg,checks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names=list(dict.fromkeys(r["policy"] for r in agg));colors={"O":"#009E73","F":"#0072B2","S":"#D55E00"}
    fig,ax=plt.subplots(1,2,figsize=(12,4.8));x=np.arange(len(names))
    for i,m in enumerate(colors):
        rows=[next(r for r in agg if r["policy"]==n and r["method"]==m) for n in names]
        for a,key in zip(ax,("within_state_trace_mean","variance_times_conditions")):
            a.bar(x+(i-1)*.25,[r[key] for r in rows],width=.24,color=colors[m],label=m)
    for a in ax:a.set_xticks(x,labels=[n.replace("round2_","").replace("_seed","\ns") for n in names],fontsize=8);a.legend();a.grid(axis="y",alpha=.2)
    ax[0].set_ylabel("Mean conditional trace variance (G=4)");ax[1].set_ylabel("Trace variance x conditions/group")
    fig.suptitle("Exact logit-space gradient quality; fixed policies, not learning curves")
    fig.tight_layout();fig.savefig(OUT/"gradient_quality.png",dpi=180);fig.savefig(OUT/"gradient_quality.svg");plt.close(fig)
    L=["# 第三轮：解析梯度与信用估计器质量", "", "Stage A PASS；完全基于冻结概率缓存，无模型前向、反向、训练或API。使用初始策略及第二轮三个seed的S0/S3共7个固定策略点，缓存/adapter哈希见policy_points.json。", "",
       "## 公式与验证", "", "对state s，z_j=logit(action1)-logit(action0)，score=a_j-p_j(1)。J_s=0.7(q0+q1)-0.7+0.25q0q1，dJ_s/dz_j=(2t_j-1)q_j(1-q_j)(0.7+0.25q_other)。完整动作枚举、中心差分与三种估计器的精确均值互相验证。", "",
       "O是leave-one-rollout-out，不做组标准差归一化；F使用两次None删除的原始delta；S只使用独立均匀选中的一次删除并乘2。所有score项的group平均均除以G=4。删除baseline不依赖本组件动作，RLOO baseline不依赖本条rollout。", "",
       "每state穷举256组动作，S再枚举16个删除配置，共4096种；按独立策略概率加权。Cov=E[(g-Eg)(g-Eg)^T]，MSE=trace(Cov)+squared_bias；cosine零向量按0计入，不丢弃样本，norm阈值1e-14。", "",
       f"最大有限差分误差{checks['max_finite_difference_error']:.3e}；最大精确均值-解析梯度误差{checks['max_oracle_mean_error']:.3e}。所有84个state×policy×method各10000个IID模拟样本，合计840000个估计器；mean、cov关于精确均值的二阶矩、cosine均在6个精确分布标准误+1e-12内。没有按结果重选MC种子。完整矩阵、偏差、MSE与MC误差在gradient_exact.json和gradient_mc.json。", "",
       "## 均匀四状态汇总", "", "以下variance为四个条件方差trace的平均，不混入状态选择方差；cosine为对各state自身oracle的条件cosine再平均。variance×cost对应固定策略下独立分组的渐近评价预算效率，不等于实际学习效率。", "",
       "| 策略点 | 方法 | 条件方差trace均值 | 均方偏差最大值 | MSE均值 | cosine均值 | variance×cost |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in agg:
        rows=[q for q in exact if q["policy"]==r["policy"] and q["method"]==r["method"]]
        L.append(f"| {r['policy']} | {r['method']} | {r['within_state_trace_mean']:.8f} | {max(q['squared_bias'] for q in rows):.2e} | {statistics.mean(q['MSE'] for q in rows):.8f} | {r['mean_conditional_cosine']:.6f} | {r['variance_times_conditions']:.8f} |")
    L += ["", "## 逐状态数值", "", "| 策略 | state | 方法 | oracle (z0,z1) | mean (z0,z1) | Cov00 / Cov01 / Cov11 | trace Var | MSE | cosine | P(zero) |", "|---|---|---|---|---|---|---:|---:|---:|---:|"]
    for r in exact:
        c=r["covariance"];fmt=lambda x:", ".join(f"{v:.6f}" for v in x)
        L.append(f"| {r['policy']} | {r['state']} | {r['method']} | {fmt(r['oracle'])} | {fmt(r['mean'])} | {c[0][0]:.6f} / {c[0][1]:.6f} / {c[1][1]:.6f} | {r['trace_variance']:.6f} | {r['MSE']:.6f} | {r['mean_cosine']:.6f} | {r['zero_vector_probability']:.6f} |")
    L += ["", "## Sparse额外方差与解释边界", "", "对每个固定父group都验证E_J[g_S | B_1..B_4]=g_F。因此Cov(S)=Cov(F)+E_B Cov_J(S|B)，差矩阵半正定。Sparse保留了Full的总体均值，但随机丢弃组件产生额外有限样本噪声；不能把它称为总体梯度有偏或永久丢失期望信息。代价是F每group12个条件，S为8，O为4；成本缩放后的方差排序需独立检查。", "",
       "gradient_exact.json另外报告两种状态汇总：同名两个组件坐标的随机state混合Cov=平均条件Cov+oracle跨state的Cov；以及真正四state×两组件的8维policy-table oracle与8×8随机state协方差。后者避免把不同state的logit坐标错误当成同一参数。均衡四state各一组并平均时，8维trace为平均条件trace/4；状态选择方差与条件动作/删除采样方差不同。", "",
       "所有质量指标都在二值动作logit空间。Qwen/LoRA有跨组件和状态共享的Jacobian，且还经过AdamW与梯度范数裁剪；未测参数Jacobian或完整参数梯度方差，不能声称神经网络参数方差同样排序或必然学得更好。", "",
       "![Exact gradient quality](D:/Proj/harness-rsi/round3_credit_assignment/gradient_quality.png)", ""]
    (OUT/"GRADIENT_ORACLE_REPORT.md").write_text("\n".join(L),encoding="utf-8")

if __name__=="__main__":main()
