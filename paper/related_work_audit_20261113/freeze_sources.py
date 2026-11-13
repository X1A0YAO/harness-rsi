"""Freeze the primary-source audit and exact scalar check; no model operations."""
import hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
papers=[
 ('Evo2','Evolving the Evolver through Weight-Harness Co-Evolution','https://arxiv.org/html/2610.13025v1','v1','3.3;4.6/Table5','Training and fixed-search trained/untrained controls are established precedents.'),
 ('HarnessEvo','Where Does Harness-Optimization Value Live? Localized Gains and the Budget-Splitting Trap in Self-Evolving LLM Agents','https://arxiv.org/html/2609.02889','displayed page','4.3;6;7','LOI/LOO restricted search and budget allocation overlap; different estimand from a single-bundle deletion baseline.'),
 ('HarnessLens','Verify Smarter, Evolve Further: Efficient Harness Evolution through Behavior-Aware Verification','https://arxiv.org/html/2608.27311','displayed page','4.3;6;Appendix C','Task selection and attributable-evidence verification are prior work.'),
 ('SkillSV','What Is a Skill Worth? Structure-Aware Shapley Valuation of Agent Skills','https://arxiv.org/html/2608.04562v1','v1','3.2;3.3','Valid structural counterfactuals, pairing and rollout budgets are precedents.'),
 ('SBCO','Self-Supervised, Verifier-Grounded Harness Optimization For Planning Agents','https://arxiv.org/abs/2608.10157','v1','abstract','Block-coordinate harness optimization with a fixed meta-agent is described.'),
 ('ModularRSI','Modular and Generalizable Recursive Harness Self-Improvement','https://arxiv.org/html/2609.14857v2','v2','abstract;3;4','Module separation and benchmark-disjoint transfer protocols are precedents.'),
 ('BeyondPrompts','Measuring and Optimizing LLM Tool-Agent Harnesses','https://arxiv.org/html/2609.05736v2','v2','abstract;3;4','Held-out reliability and budget-aware selection are precedents.'),
 ('UpdatingBenefit','Harness Updating Is Not Harness Benefit: Disentangling Evolution Capabilities in Self-Evolving LLM Agents','https://aclanthology.org/2026.emnlp-main.2326/','ACL proceedings page; arXiv v2 also checked','abstract','Producing useful updates and benefiting from them are separate measured capabilities.'),
 ('HDA','Harness-Delta Attribution: Dissecting Gains From Harness Evolution','https://arxiv.org/abs/2610.22466','v1','abstract','Apparent evolution gain can involve overfitting and inference scaling; broad transfer needs evidence.'),
 ('MIPRO','Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs','https://aclanthology.org/2024.emnlp-main.525/','ACL proceedings page','abstract','Module-level program optimization and credit assignment precede harness-RSI.')]
data={'checked_on':'2026-11-13','timezone':'Asia/Shanghai','primary_sources_only':True,
 'coverage':'Targeted audit of ten sources, not systematic proof of novelty or absence',
 'queries':['harness improvement component credit assignment trained proposer counterfactual budget',
            'harness self improvement learning evolver counterfactual attribution evaluation budget 2026'],
 'search_domains':['arxiv.org','aclanthology.org'],
 'papers':[dict(zip(['id','title','url','version','sections_checked','project_implication'],row)) for row in papers],
 'metadata_flags':[{'id':'HarnessEvo','flag':'Displayed submission date 2026-06-25 does not align with numeric ID month2609; not used for chronological priority.'}],
 'claim_policy':'Positive mechanisms supported by inspected sections; no global absence/first-method claim from search coverage.'}
with (BASE/'SOURCES.json').open('x') as f:json.dump(data,f,indent=2,ensure_ascii=False)
r=json.loads((ROOT/'credit_validity_boundary_v1/RESULTS.json').read_text())
assert r['status']=='PASS_EXACT_DEPENDENCE_BOUNDARY' and len(r['cases'])==9 and r['joint_probability_terms']==108
case=next(c for c in r['cases'] if (c['p'],c['q0'],c['q1'])==('1/2','1/10','9/10'))
assert case['true_gradient']=='9/20' and case['deletion_credit_gradient']=='1/4' and case['bias']=='-1/5'
assert (ROOT/'credit_validity_boundary_v1/exit_code').read_text().strip()=='0'
assert not (ROOT/'bottleneck_diagnostics/backward_scaling_probe_v1/execution').exists()
evidence=[BASE/'SOURCES.json',BASE/'REVIEW.md',ROOT/'paper/MANUSCRIPT.md',
 ROOT/'credit_validity_boundary_v1/check.py',ROOT/'credit_validity_boundary_v1/RESULTS.json',
 ROOT/'bottleneck_diagnostics/backward_scaling_probe_v1/CPU_ADMISSION.json']
audit={'status':'PASS_SOURCE_REGISTER_AND_EXACT_BOUNDARY_AUDIT','source_count':10,'exact_cases':9,
 'new_model_operations':0,'new_optimizer_updates':0,'GPU_path_diagnostic_executed':False,
 'ACL_goal_complete':False,'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in evidence},
 'audit_source_sha256':sha(Path(__file__))}
with (BASE/'AUDIT.json').open('x') as f:json.dump(audit,f,indent=2)
print(json.dumps({k:v for k,v in audit.items() if k!='input_sha256'},indent=2))
