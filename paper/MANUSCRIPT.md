# From Credit Quality to Learning Efficiency in Budgeted Harness Policy Optimization

**Working manuscript / synthetic learning pilot with frozen-model task diagnostics, incomplete.** No cost-matched learned real-harness benchmark,
confirmed method advantage, comprehensive novelty claim or ACL-ready submission is
asserted. Authors, venue/year and final title remain unset.

## Abstract

Component-level counterfactual feedback is an appealing learning signal for harness
improvement, but it requires additional evaluations. We study the distinction
between credit-estimator quality and learning efficiency in a restricted four-state,
two-component policy optimization pilot. Exact enumeration verifies that outcome
leave-one-rollout-out, full component leave-one-out and sparse component leave-one-out
estimate the same population gradient under independent component sampling. At initialization, full component credit has
substantially lower logit-gradient variance, while sparse selection adds conditional
deletion variance. This advantage does not translate into superior evaluation-budget
learning in the one complete neural-training seed: at576training evaluator conditions,
expected return is0.154365for outcome-RLOO,0.112279for sparse and0.091516for full credit.
We report all incomplete runs and distinguish fixed-policy covariance, optimizer
transformations and evaluation costs. These observations motivate testing cost-aware
residual credit rather than assuming that finer attribution necessarily improves RL.
They do not establish performance on actual harness edits. Separate full-information
controls improve return but reveal state-level regressions hidden by the mean. A
subsequent gradient-instrumentation check stops on a prespecified numerical mismatch,
limiting causal interpretations of reconstructed parameter-gradient directions.
Subsequent zero-update language-task probes first expose output/interface failures.
After interface repair, a frozen-proposer pilot scores 10/16 versus the parent
11/16 on project-new query tasks. A four-development-task nine-configuration grid
shows no better fixed configuration but a hindsight per-task ceiling of 3/4 versus
2/4. Exact analysis of this saved grid finds that a full policy-marginal baseline
reduces single-estimator logit variance, while two-sample outcome RLOO has lower
error under the specified fresh-evaluation budget. These are frozen-policy
diagnostics, not learned-harness, neural credit-efficiency or transfer results.

## 1. Research question and contribution boundary

Harness optimization seeks changes to prompts, memory, tool interfaces or control
logic around an executor. Our long-term goal is a reinforcement-learning proposer
that learns useful harness edits under a finite evaluation budget. The current
implementation is much narrower: two independently sampled binary configuration
choices whose rewards are computed by a deterministic toy function. No generated
code patch is studied. The learning evidence concerns this binary toy; separate
frozen-model draft/review task diagnostics below do not evaluate learned harness
optimization or agent-task transfer.

The present contribution is an auditable mechanism diagnostic: compare correct
credit estimators, quantify the extra noise from evaluating one random component,
and ask whether a lower-noise estimator is better under the same evaluation budget.
The estimator identity itself is not novel. An eventual ACL contribution still
requires a differentiated method and credible real-task evidence.

## 2. Related work

[Ahmadian et al. (ACL2024)](https://aclanthology.org/2024.acl-long.662/) revisit
REINFORCE-style RLHF; their RLOO baseline motivates our non-standardized outcome
control. Their LLM preference-alignment results are not evidence for harness editing.
[COMA](https://arxiv.org/abs/1705.08926) marginalizes a single agent action in a
centralized critic. Our literal None-deletion reward is an action-independent
component baseline under the toy factorization, not an implementation of that critic.
[Wu et al.](https://arxiv.org/abs/1803.07246) study unbiased action-dependent
factorized baselines, so we do not claim that using policy structure to reduce
variance is new. [Tucker et al.](https://proceedings.mlr.press/v80/tucker18a.html)
show why baseline variance arguments and implementation choices require separate
empirical scrutiny. These are a focused primary-source context check, not a complete
or current novelty review of harness-RSI.

Harness-specific work further limits the novelty of a broad training or attribution
claim. [Evo²](https://arxiv.org/html/2610.13025v1) trains a Proposer–Reflector through
SFT and GRPO; its Section 4.6 compares trained and untrained evolvers while fixing
the executor, search procedure and parent harnesses. Training a harness proposer,
or introducing this kind of control, is therefore not our novelty claim.
[HarnessEvo](https://arxiv.org/html/2609.02889) combines slot-level LOI/LOO with
iso-budget evolution and studies the harm of uniform budget splitting. Its probes
rerun restricted evolution rather than deleting a component from our single sampled
bundle; that difference in estimand matters without removing the prior-art overlap.

[SkillSV](https://arxiv.org/html/2608.04562v1) estimates structured skill-unit values
with paired, budgeted counterfactual rollouts. [HarnessLens](https://arxiv.org/html/2608.27311)
uses behavior-relevant verification and attributable evidence to select updates.
[SBCO](https://arxiv.org/abs/2608.10157) and
[ModularRSI](https://arxiv.org/abs/2609.14857) provide further structured optimization
and modular-evolution precedents. These works prevent presenting component structure,
deletion feedback, or verification-cost awareness alone as a new contribution.

Evaluation must also separate update production, harness use and transfer.
[Lin et al.](https://aclanthology.org/2026.emnlp-main.2326/) distinguish updating
capability from benefiting from an updated harness.
[Beyond Prompts](https://arxiv.org/html/2609.05736v2) emphasizes held-out reliability
under a selection budget, while [HDA](https://arxiv.org/abs/2610.22466) separates
overfitting and inference-scaling contributions to apparent evolution gains.
Earlier [MIPRO](https://aclanthology.org/2024.emnlp-main.525/) addresses instruction
and demonstration optimization across modules in LM programs. Our remaining question
is whether a valid component-credit signal repays its total acquisition cost through
transferable proposer learning, compared with budget-matched outcome learning and
frozen search. This is an empirical question, not an established unoccupied niche.
The [targeted source audit](related_work_audit_20261113/REVIEW.md) records coverage
and corrects overbroad statements in historical notes; it is not a systematic survey.

A later [primary-method comparison](../overnight_exploration_20261115/RELATED_WORK_COMPARISON.md)
adds five direct precedents. [STACKFEED](https://aclanthology.org/2025.emnlp-industry.176.pdf)
uses COMA-inspired textual reflection and MCTS for KB edits; it is not the numerical
COMA actor update. [Cantante](https://arxiv.org/html/2605.13295v1) contrasts joint
configuration trajectories using a prompted attribution model and local prompt
optimizers. [CHILL-Harness](https://arxiv.org/html/2607.25825v1) explicitly trains
workflow-effect and decision modules on offline paired execution/trajectory evidence
and freezes them for evaluation; historical notes treating it as inference-only
or as no counterfactual learning are corrected. Its test cost excludes separately
tracked offline acquisition, an important boundary for our full-cost question.
[MultiPrompter](https://arxiv.org/pdf/2310.16730v1) trains prompt-generating policies
and centralized value functions with PPO/GAE, mainly for text-to-image generation.
[HarnessX](https://arxiv.org/html/2606.14249v3) combines nonparametric harness edits
with GRPO on the task model's output trajectories, which differs from confirmed
training of a harness-editing proposer. These are source-checked descriptions,
not reproductions; no unoccupied-niche claim follows from this limited comparison.

## 3. Environment and estimators

States are00,01,10,11with uniform target distribution. Correct actions are
`t0=x XOR y` and `t1=1-y`. Each present component receives+0.35if correct and−0.35
otherwise, with a+0.25bonus when both are correct. Deletion is None, distinct from0.
For correct-action probabilities q0,q1,

`J_s=0.7(q0+q1)-0.7+0.25q0q1`.

For relative action logits z_j, its derivative is
`(2t_j-1)q_j(1-q_j)(0.7+0.25q_other)`.
The initial uniform-state return is0.0746746202; a uniform random policy has0.0625
and the fully correct policy0.95.

For G=4bundles, O uses `A_i=R_i-sum_{k!=i}R_k/3` with both component scores.
F uses `delta_ij=R_i-R_deleted_ij` for both components. S selects one J_i uniformly,
uses `2delta_i,J_i`, and leaves the other policy-credit term zero. Every estimator
is averaged by G, with no group standard-deviation normalization. All primary neural
arms use one fresh group per step (K=1), without PPO ratio clipping or KL regularization.

## 4. Exact-gradient analysis

The action-independent-baseline condition is essential. For an autoregressive edit
bundle, later edits can depend on an earlier sampled edit, so deleting that earlier
edit while retaining its descendants does not necessarily yield an action-independent
baseline. A separate [exact scalar boundary check](../credit_validity_boundary_v1/REPORT.md)
uses `a1~Bernoulli(p)`, `a2|a1~Bernoulli(q_a1)` and `R=a1+a2`.
Deleting a1 gives credit a1 and expected score gradient `p(1-p)`, whereas the total
policy gradient is `p(1-p)(1+q1-q0)`. At p=0.5,q0=0.1,q1=0.9 these are0.25and0.45.
Nine rational-number cases and finite differences verify the distinction. This is
a standard baseline-condition counterexample, not a new theorem or a refutation of
our independent-action toy. Sampling or residual corrections toward a Full target
do not repair a mismatch between that target and the intended policy gradient.

We use saved probabilities from the initial policy and the second-round S0/S3
endpoints for three seeds, seven fixed policies in total. Each state has256ordered
G=4action groups. For S,16deletion configurations per group give4096weighted cases.
Expected gradients, covariance, bias, MSE and expected cosine are calculated exactly;
zero-estimate cosine is defined as0. Independent fixed-seed MC checks use10000samples
per state, policy and method,840000estimates in total, with predeclared six-standard-error
bounds for means, second moments and cosine.

All estimators match the analytic mean within1.915e-15. At initialization:

| Estimator | Mean conditional trace variance | Mean cosine | Variance × training conditions/group |
|---|---:|---:|---:|
| O | 0.04206780 | 0.833887 | 0.16827119 |
| F | 0.00244499 | 0.995717 | 0.02933993 |
| S | 0.02405218 | 0.903790 | 0.19241740 |

Full is the conditional expectation of Sparse given the parent bundles. The
covariance decomposition gives a positive-semidefinite difference, including for
fixed-policy **raw parameter** gradients under the fixed shared Jacobian. This
qualitative result does not quantify LoRA variance, compare F with O from trace
alone, or survive arbitrary nonlinear norm clipping. See the separate proof note.

![Exact gradient quality](../round3_credit_assignment/gradient_quality.png)

### 4.1 How much can component allocation alone recover?

A subsequent finite CPU diagnostic holds the seven policies and deletion credits
fixed. Write h_j for the scalar score-times-credit in logit coordinate j. Independent
one-component importance sampling with probabilities rho has conditional selection
trace `h0^2/rho0 + h1^2/rho1 - h0^2 - h1^2`. Its parent-conditional optimum is
`rho_j proportional |h_j|`, leaving trace `2|h0*h1|`; a state-fixed optimum instead
uses `rho_j proportional sqrt(E[h_j^2])`. Group covariance adds the expected
selection covariance divided by G. This is established importance-sampling algebra,
not a new estimator; see [Katharopoulos and Fleuret](https://proceedings.mlr.press/v80/katharopoulos18a.html).

The parent oracle reduces uniform Sparse's mean conditional trace by 1.92–24.50%
across the seven points. Its remaining trace is 4.36–16.07 times Full's. Even charging
only the nominal eight conditions and ignoring oracle-information acquisition,
its conditional variance-cost product beats Outcome only at the two seed42
endpoints. These optimistic bounds do not evaluate an implementable adaptive rule.
They apply only to independent single-index HT selection in these coordinates,
excluding correlated sampling, altered baselines and residual control variates.

State design also matters: adding the common state-selection covariance for an
IID uniform-state eight-logit policy table makes Outcome cheapest at all seven
points. This is a counterfactual design, not the historical training protocol,
which used balanced round-robin states. For fixed-policy averaging of one group
per state, trace divides by four while cost multiplies by four, recovering the
conditional product. Neither calculation models sequential AdamW learning.
See the [complete allocation report](../credit_allocation_diagnostic_v1/REPORT.md)
for exact matrices, paired endpoints, hashes and validation. No new model inference
or training accompanies this extension.

## 5. Neural learning pilot

We retain the fixed Qwen3-1.7B revision, NF4/BF16 QLoRA r8/alpha16 on q_proj/v_proj,
AdamW lr1e-5and global gradient norm cap1. States follow a balanced seed-controlled
round-robin order; proposal and deletion draws use separate RNG streams. Initial
LoRA tensors are restored before every arm and the optimizer is recreated. Exact
J, each state's correctness probabilities and entropy are monitored every4groups.

Only seed42has a complete five-arm comparison. The interrupted seed43O48trace has
46steps but no final adapter or completion status; seed44was not started. It is not
a second completed replication. Three smoke runs preceded the main arms.

| Arm | Updates | Training evaluator conditions | Final J | nAUC over own observed budget |
|---|---:|---:|---:|---:|
| O48 | 48 | 192 | 0.086967 | 0.079168 |
| S48 | 48 | 384 | 0.092896 | 0.085201 |
| F48 | 48 | 576 | 0.091516 | 0.079572 |
| O144 | 144 | 576 | 0.154365 | 0.103606 |
| S72 | 72 | 576 | 0.112279 | 0.095320 |

Across equal48updates, F's final advantage over O is0.004549but it uses three times
the training conditions; F trails S by0.001380. At the same576conditions, F trails
O144and S72both in final J and whole-interval nAUC. The cost-matched comparison is
not matched GPU compute or matched update count. Own-budget nAUC must not be compared
across unequal interval endpoints; the released paired results also use actual
common intervals with piecewise-linear interpolation, without extrapolation.

![Equal evaluation budget, one seed](../round3_credit_assignment/equal_budget.png)

### 5.1 Full-information controls and measurement validation

A separately authorized seed42 diagnostic uses the same 1.7B QLoRA interface and
optimizer settings, but supplies additional information. CE minimizes mean correct-label
cross-entropy across all eight state/component pairs. Exact-J differentiates the
closed-form uniform-state expected return. Each has a one-update implementation gate
and a fresh, independently restored 48-update main arm. These are expressibility and
optimization controls, not cost-matched RL algorithms.

| Control | Main updates | Final exact J | Minimum correct probability | Correct probabilities improved |
| --- | ---: | ---: | ---: | ---: |
| Initial | 0 | 0.074675 | 0.306650 | — |
| CE | 48 | 0.279333 | 0.530414 | 8/8 |
| Exact-J | 48 | 0.320746 | 0.223235 | 5/8 |

CE's final greedy choices are all correct, but neither control meets the prespecified
criterion of all eight correctness probabilities at least 0.80 and J at least 0.58.
Exact-J's gains in states 00 and 11 outweigh a loss in state 10. In component 0 it comes
to prefer output 0 at all four states, so entropy reduction includes increased
confidence in incorrect actions. These are probability-level results, not calibration
or transfer measurements. See the [complete positive-control report](../bottleneck_diagnostics/resume_seed42_v1/REPORT.md).

An endpoint diagnostic then records eight separate unweighted margin gradients and
their Gram matrix at Exact-J48. Prescribed J weights yield negative reconstructed
responses for 01/component 0 and 10/component 0. CE and a counterfactual weight without
the extra q factor reverse these signs while sacrificing other responses. This
demonstrates tradeoffs among the measured vectors; it does not directly measure the
joint loss backward or an actual optimizer update at that endpoint.

This distinction became material in a subsequent, prespecified three-seed longer
experiment. It stopped during seed 42 after 16 Exact-J updates: before update 17,
the separate-gradient reconstruction differed from the actual joint gradient by
relative L2 0.060385, exceeding the frozen 0.05 gate despite cosine 0.998219 passing.
No 17th update, CE arm or later seed was run. There are no complete long-run pairs
and no valid nonzero-history AdamW comparison from this attempt. The 16-step trace
and complete checkpoint are released as partial evidence, not a sixth complete arm.

CPU decomposition of saved arrays finds almost unchanged absolute error norms
(0.059866 at t=0 and 0.060322 at t=16) but a smaller true joint gradient. The sum of
weighted individual norms divided by reconstructed-gradient norm grows from 11.18 to 14.09.
Thus cancellation amplifies the relative mismatch. About 99.943% of the t=16 error
energy is in LoRA B. A best global rescaling leaves relative residual 0.060379;
float32 versus float64 summation of the same saved vectors differs by only 2.11e-7
relative to the joint gradient. These checks do not isolate the backward-kernel,
precision or nondeterminism source.

In exact arithmetic, differentiation is linear in an upstream scalar. Its numerical
realization should not be assumed to commute with post-backward reweighting without
validation. We therefore qualify the endpoint interpretation as a **reconstructed
direction**, pending same-endpoint comparison with the true joint backward. For a
reconstruction error e, the response uncertainty obeys `|a_i^T e| <= ||a_i|| ||e||`.
High aggregate cosine does not establish the sign of every small response. The
[claim qualification](NUMERICAL_CLAIM_QUALIFICATION_20261113.md) and
[failure report](../bottleneck_diagnostics/optimizer_history_execution_v2/REPORT.md)
retain the full distinction between exact identities, measured vectors and training.

A separately approved, zero-update follow-up compares three backward paths at the
saved t=16 parameters. A is the joint loss backward; B applies the same detached
float32 upstream weights before individual margin backwards; C applies them after
unweighted backwards. All 24 pair probabilities reproduce the saved point exactly,
and the LoRA parameter hash is unchanged. B and C have relative L2 discrepancies
0.039697 and 0.060383 from A. Their ratio 0.657422 fails the predeclared criterion that
B should have at most half C's mismatch. Thus before-backward weighting improves
agreement in this measurement but does not isolate the entire source or provide
an exact reusable Jacobian. B also enforces opposite two-logit derivatives through
the margin representation, whereas the original float32 derivatives satisfy that
relation only numerically; their residual and other backward-path differences were
not independently isolated. The 17-backward, 24-forward measurement includes no
optimizer update, repetition or kernel change; it does not restore the stopped
long-run comparison. See the [audited path report](../bottleneck_diagnostics/backward_scaling_probe_v1/REPORT.md).

This joint/reconstructed-path discrepancy does not prove that all direct joint-loss
training is invalid. A later CPU-only full-upstream implementation stops at its
512MiB process-memory gate (519.355MiB observed in its second preserved version),
before completing integration. No Qwen or GPU check is performed; a CPU budget
failure is not evidence of CUDA failure. See the
[implementation stop report](../bottleneck_diagnostics/upstream_vjp_preparation_20261115_v2/REPORT.md).

The saved t=16 vectors also permit a CPU-only sign check without another backward.
All eight response intervals `G_i^T d_reconstructed +/- ||G_i|| ||e||` exclude zero
and agree with direct saved-vector products against the joint-gradient ascent
vector. The two XOR entries remain negative. This is robust fixed-vector geometry
at t=16, not a validation of finite parameter responses or of the different
Exact-J48 endpoint. The saved raw and unit-row Gram spectra put 96.18% and 96.10% of
trace in their first two directions, with all eight eigenvalues positive; this is
local energy concentration, not a model-capacity bound. See the
[saved-vector audit](../bottleneck_diagnostics/response_robustness_cpu_v1/REPORT.md).

### 5.2 Credit cost under a fixed saved-gradient map

A CPU enumeration applies the O/F/S coefficient distributions to that same saved
t=16 margin-gradient Gram. This is explicitly a fixed-linear-map proxy: the measured
joint-gradient mismatch does not provide a uniform error bound for arbitrary sampled
credit weights. It is therefore not a measurement of actual QLoRA gradient covariance.

For balanced four-state groups, proxy variance times nominal evaluator conditions
is 245.906 for Outcome, 33.374 for Full and 287.079 for uniform Sparse. Full retains a
strong idealized cost advantage even after accounting for shared directions; the
proxy does not support explaining its learning gap simply by asserting that geometry
must reverse the logit-trace ordering. This endpoint is not a historical F48 policy.

An optimistic parent-oracle Sparse design, selecting in proportion to each saved
contribution norm, gives 238.080, just 3.18% below Outcome, before paying for its
additional information. In contrast, IID state selection adds substantial between-
state variation and makes Outcome the cheapest of these designs. Historical training
used balanced cycling, so the IID calculation is a different sampling design, not a
measured cause of the old learning gap. All 34,816 finite-support estimates agree with
the analytic mean within 2.03e-15; no new model operations accompany this enumeration.
Full matrices and limits are in the [CPU proxy report](../bottleneck_diagnostics/credit_geometry_proxy_cpu_v1/REPORT.md).

## 6. Interpretation and prospective method

The observed pattern separates three propositions: component baselines can improve
fixed-policy gradient quality; random deletion sacrifices some of that quality;
neither fact guarantees better nonstationary, norm-clipped AdamW learning per
evaluation. The current pilot does not identify the cause of the learning gap.
Possible mechanisms require measurements of optimizer transformation, parameter
geometry, fresh-group exposure and capacity/interface limits.

A read-only recount of saved raw norms finds that all48F48and all48S48updates
activate the global norm cap, compared with46of48O48updates. This confirms that a
nonlinear transformation is routinely applied; it does not identify clipping as
the cause of the learning gap. The recount makes no new model or reward calls and
its input hashes are saved in VERIFIED_EVIDENCE.json.

A prospective model-assisted residual estimator predicts both component credits
cheaply and importance-corrects one selected residual. It conditionally recovers Full's
mean while targeting Sparse-like evaluation cost. This is a standard control-variate
idea whose harness-specific efficacy and novelty remain unproven. No surrogate was
trained or evaluated in this manuscript; zero/perfect predictions are algebraic
boundaries, not deployable algorithm results.

### 6.1 Prospective language-task evaluation and feedback validity

An offline source/metadata audit freezes one official IFEval revision without
running a verifier or language model. It finds 541 unique prompts and a prespecified
resource-feasibility subset of 513 after URL/long-output exclusions. A deterministic
candidate allocation assigns 64 training, 16 development, 16 pilot, 32 IID query,
16 transfer-support and 32 OOD-query items. These are candidate IDs, not evaluated
tasks or a completed transfer result.

All nine constraint families in the original data form one co-occurrence component.
The proposed change-case holdout therefore means that one family is absent from RL
training; it is not a guarantee of wholly disjoint family sets. Half of the selected
48 OOD/support items also contain familiar families. Moreover, three upstream
language-related checkers return success on a specified language-detection exception;
33 of those 48 items involve these checkers. After one failed environment bootstrap,
read-only localization and a separately counted CPU correction enable the first
fixed fixture grid. Across two predetermined detector seeds, three nonlinguistic
strings pass both pure-English and pure-French checks (12 accepted checks); the
same strings are rejected by all 24 case/compound checks. Irrelevant but suitably
formatted English sentences pass 10 of 24 additional fixture checks. All 44
implementation controls pass. These are selected handwritten inputs, not actual
IFEval task responses or a model exploit-rate estimate. The static 33-item
association must not be relabeled as 33 exploitable items. See the
[source audit](../overnight_exploration_20261113/ifeval_metadata_v1/REPORT.md) and
[completed CPU fixtures](../overnight_exploration_20261113/verifier_repair_v2/REPORT.md).

The prospective harness has independently proposed drafting and self-review text
slots around a fixed two-generation Executor. Deletion restores a parent slot.
All slot combinations must satisfy resource/legality constraints before sampling:
joint rejection followed by resampling can couple otherwise independent proposals
and invalidate the simple deletion-baseline argument. Task and slot bounds must
therefore be enforced without conditioning one component on the sampled other.

A pure-Python contract prototype checks restoration, declared split access and
reservation-before-call budget boundaries on handwritten fixtures. A subsequent
[v2 journal contract](../overnight_exploration_20261113/contract_v2/REPORT.md) binds
actual frozen task IDs, persists fsync-backed snapshots and checks receipt-derived
resource conservation on mock calls. It has no model runner, tokenizer validation,
proved sampler/adapter isolation or physical crash/concurrency validation. The
first verifier setup failure is retained separately from the counted correction;
no training attempt was restarted. Formal constraint scores still need a separate
task-utility interpretation and costed quality controls. These engineering and
fixture checks do not establish that proposer RL improves a language-task harness.

A tokenizer-only preflight retains all 176 candidate IDs and verifies an explicit
segmented input contract, with a maximum Executor input envelope of 839 tokens.
The contract preserves bounded draft generation IDs rather than assuming that
decode-and-retokenize preserves token count. Its IDs differ from canonical full-text
tokenization on fixed repeated-ASCII review fixtures despite equal decoded text;
no model-behavior equivalence is asserted. This preparation has no inference,
adapter-isolation, task-utility or learning evidence; details are in the
[input contract audit](../overnight_exploration_20261113/input_contract_v1/REPORT.md).

To make content-answer utility explicit, a separate offline GSM8K candidate audit
checks 8,792 gold records and freezes 176 question groups without model scoring.
Official first-marker string EM and a unique-final-line exact-numeric candidate
metric differ on 10 of 20 targeted handwritten fixtures; they are different
estimands, not interchangeable scores or a model exploit-rate measurement.
This candidate audit itself runs no GSM8K inference or training. Separately
authorized frozen-model probes are distinguished below. Official train/test separation
does not establish task-family OOD transfer; the broader learned-improvement claim
still requires reviewed, cost-matched real-task learning and transfer experiments.
The [candidate audit and strong-search protocol](../overnight_exploration_20261113/gsm8k_candidate_v1/REPORT.md)
are preparation artifacts rather than performance or novelty evidence.

#### Frozen-model task diagnostics and interface readiness

A separate metadata exposure audit maps all 76 historical generation requests to
the frozen candidate task IDs: 56 Executor and 20 Proposer requests involve eight
distinct pilot IDs, with Proposer metadata restricted to four support IDs. The
four pilot query IDs come from the official training split. None of the 64
candidate official-test IDs occurs in these recorded request ID lists. This is
not a pretraining-decontamination, arbitrary-prompt-isolation or human-blindness
claim. A prospective role-by-purpose contract rejects evaluation IDs presented as
training/support feedback; its 2,464 offline decisions do not establish security
isolation or authorize a model run. The pilot remains development evidence, and
official test membership does not imply task-family OOD. See the
[exposure audit and access limits](split_exposure_20261114/REPORT.md).

The first three separately authorized, zero-update Qwen3-1.7B probes supply limited real-task
observations, not a learned-harness benchmark. A read-only recount of 52 saved
artifacts distinguishes 76 generations and four sequence-score replays (80
high-level requests across three model loads), with zero training updates. These
are historical compute counts, not 80 independent tasks or three seed replications.
The first worker completed its task flow, but the controller failed final host
telemetry and the attempt remains STOP_NO_RETRY. The later two controllers completed.
The [recount and sources](real_task_evidence_20261114/REPORT.md) preserve this distinction.

In the first probe, the parent achieves 2/4 correct on a frozen four-question
query subset and a fixed manual harness 0/4. Support selection retains the parent;
its selected-query result is a cached copy, not an independent repeat. Neither
sampled candidate is evaluated on query. All four proposed slots repeat one exact
prompt sentence. A subsequent paired four-example review intervention removes
literal placeholders but changes strict format-valid/correct counts from 1/4 to
0/4; deleting the copied prompt sentence raises raw proposal diversity from one
to four texts without executing or establishing the utility of those proposals.

A third, separate interface probe observes 1/4 correct under the original review
format and 0/4 accepted numeric-only payloads (three length terminations). A
registered whole-operation-ID interface accepts 1/4 proposals; the other three
include an ID plus description, which the unchanged strict parser rejects. The
accepted ID is not executed on tasks. These are observed interface outcomes under
fixed prompts and repeated diagnostic examples, not evidence that the model lacks
capacity, that arbitrary formatting fixes fail, or that credit assignment explains
the toy learning ranking. Do not pool the different interfaces as one accuracy
estimate or treat repeated baseline streams as independent trials.

A subsequently authorized menu-display by footer-consistency factorial completes
16 real requests after the 92-control CPU repair (55 syntax-checked files). The
original inline-menu/conflicting-footer cell has 1/4 strict whole-ID compliance;
separating IDs from descriptions, making the footer ID-consistent, or combining
both each yields 4/4 on the four matched streams. Each factor rescues three of
eight pairs without regression, entirely when the other factor remains at its
original level; the rate interaction is -0.75. This is a descriptive overlapping
rescue, not a significance claim or an additive benefit of combining interventions.
The combined cell has non-BASE choices in both slots; the separated-menu-only
cell instead retains BASE for both draft requests. All four original-cell ID
sequences reproduce the earlier probe, and local RNG states match within streams.

All16 terminate with EOS, using125 output tokens and209.58s including admission
and successful controller closeout. No task is executed under a chosen operation,
no VALUE/Executor output gate is retested, and no parameters are updated. The
predeclared combined interface gate passes, but utility, credit-learning efficiency
and transfer remain unmeasured. Earlier syntax/import-isolation failures stay
preserved. See the [complete factorial report](../bottleneck_diagnostics/menu_footer_real_execution_v6/REPORT.md).

#### Frozen configuration utility after interface repair

A separately approved pilot uses eight support and sixteen project-new GSM8K
training-split query tasks. Existing project task IDs and normalized duplicates
are excluded; this does not imply absence from base-model pretraining. H0, fixed
alternative H1, and support-selected frozen-proposer H2 score 11/16, 9/16 and 10/16
correct, with 15/16, 14/16 and 15/16 strict outputs. H2 rescues no parent errors and
introduces one regression. Four complete proposals contain only two unique joint
configurations; selection is sealed before query scoring. All correctness
regressions are strict numeric errors. The run consumes 200 requests, 96 fresh
draft/review pipelines, 11,639 generated tokens and 1,285.455 seconds, with one
load and no updates. Discovery and evaluation are not equal-budget methods;
these query tasks are now development evidence. See the
[frozen utility report](../bottleneck_diagnostics/newtask_utility_20261115_v2/REPORT_AB.md).

A subsequent approved grid evaluates three draft by three review operations on
four already-seen tasks chosen by task-ID hash. The parent and seven other
configurations each solve 2/4; one solves 1/4. Hindsight per-task selection solves
3/4, which is not a deployable policy result. One configuration rescues one task
and harms another. Collection uses 72 fresh Executor requests, 4,475 generated
tokens and 567.303 seconds, with no updates. The 36 pipeline observations yield
288 ordered parent/edit labels, but 22 positive labels cover just two tasks and
244 comparisons tie. They are not independent new rollouts or a validated
training set. Constant BASE already improves on the uniformly distributed
weak-parent average by 1/36 on these tasks. See the
[coverage report](../bottleneck_diagnostics/config_coverage_20261115_v1/REPORT.md)
and [experience audit](../bottleneck_diagnostics/experience_readiness_cpu_20261115_v1/execution/REPORT.md).

#### Exact credit moments on the saved task grid

We reuse those rewards without model or verifier calls. For a hypothetical
independent uniform three-action policy per slot, exact rational enumeration
compares two-sample outcome RLOO with full and sparse policy-marginal baselines.
These average one action dimension with the other fixed, differing from the toy's
literal None-deletion baselines. All three are unbiased for the same six-action-logit
gradient. Average conditional covariance traces are 0.090534979, 0.047325103 and
0.109053498. Sparse's additional selection variance is verified exactly; an
independent central finite-difference check has maximum absolute error 6.522e-12.

Without draft caching, logical pipeline costs are 2, 5 and 3. At a hypothetical
120-pipeline budget balanced over four tasks, squared-L2 gradient MSEs are
0.001508916, 0.001971879 and 0.002726337. Full lowers per-estimator variance but
has higher cost-adjusted error than Outcome here. Both constant-reward tasks have
zero variance and gradient. These are fixed-table action-logit results, not Qwen
policy probabilities, parameter covariance, optimizer responses or learning curves.
Source collection's 72 requests remain charged; hypothetical budgets are not
additional model execution. Exact covariance, IID results and limits are in the
[saved-grid credit report](../bottleneck_diagnostics/saved_grid_credit_20261115_v1/execution/REPORT.md).

#### Independent new-task interaction probe and baseline assumptions

A further preregistered zero-update probe evaluates the four BASE/QUANTITIES by
BASE/RECOMPUTE configurations on eight project-new tasks, excluding historical
and reserved tasks. It consumes64 Executor requests,3,934 generated tokens and
425.221 seconds, with one frozen-model load and no backward/update. Correct counts
are6/8,4/8,5/8,5/8; all32 final outputs are strict and EOS-terminated. Switching
review guidance under QUANTITIES both rescues and harms one task, with identical
draft tokens in each matched pair. The combined edit rescues one parent error
and introduces two. The per-query hindsight ceiling is8/8 versus best fixed6/8,
which distinguishes task-conditioned selection from reusable edit improvement.
Post-hoc known-table support selection averages0.642857 and0.65 for two and four
support tasks, versus0.75 for the parent; these are split-sensitivity diagnostics,
not new independent tests or learned policies. Full traces and limits are in the
[night report](../overnight_exploration_20261115/new_question_interaction_v1/REPORT.md).

An independent [exact CPU check](../overnight_exploration_20261115/COMA_ASSUMPTIONS.md)
clarifies baseline transfer assumptions. Shared weights do not invalidate a
factorized policy's zero-mean score baseline, whereas conditioning an early action's
baseline on a dependent future action can remove a true gradient. Critic factual-Q
error, fitting on the current sample and missing stop-gradient are distinct sources
of bias. These finite examples do not validate the QLoRA backward path or diagnose
the historical optimizer's causal failure.

### 6.2 Execution-graph reuse and the cost estimand

A separate deterministic hash-backend audit checks 1,152 fixed trials spanning
proposal duplication, nonce designs, cache policies and charged parent prewarming.
All cached generated-output lists match their no-cache counterparts. For four
distinct proposals in a draft-then-review graph, cold O/F/S mock generation counts
are 8/24/16 without reuse, 8/20/14 with per-parent paired nonces and stage reuse,
and 8/17/12.9375 with a shared nonce and stage reuse. Sparse counts are exact means
over all 16 independently uniform deletion-choice configurations. Parent warm-up
is charged, not treated as free; permissions are checked before cache lookup.

Under the stated independent-group, unbiased raw-estimator and additive-cost
assumptions, a variance-times-cost comparison depends on this execution graph.
For equal draft/review unit costs, the Full/Outcome variance-ratio threshold is
8/17 with shared-nonce reuse rather than the no-reuse 1/3. This is a conditional
accounting calculation, not measured latency, variance, model speedup or learning
advantage. Shared random numbers can alter noise dependence, and the old synthetic
learning runs did not execute this graph. Their budgets or rankings are not revised.
See the [cost contract and complete traces](../overnight_exploration_20261113/stage_cache_v1/REPORT.md).

### 6.3 Budget eligibility and the normalization estimand

Correct request accounting alone does not establish valid estimator inclusion.
An exact finite CPU diagnostic uses a fixed Bernoulli policy, R(a)=a, score a-p,
target mu=p(1-p) and artificial evaluation cost 1+a. It does not model proposal
costs or empirical GPU runtime. Across 216 predeclared cases (nine p values, budgets
1 to 8, three stopping rules), each probability/cost calculation uses rational
arithmetic. A budget 1 accept-if-affordable rule discards every positive-gradient
action. A two-component HT example similarly loses the expensive component; simply
renormalizing over an affordable subset cannot restore zero inclusion probability.

Reserving the maximum whole-group cost before the current draw makes eligibility
predictable. For fixed mu and finite maximum group count, conditioning each term
gives E[sum h]=mu E[N]. This does not make the random-N sample mean unbiased:
budget 3 gives E[mean h]=mu(3-p)/2, or 5/16 rather than 1/4 at p=1/2. Fixed-N=floor(B/2)
has exact mean mu in all 63 nonempty grid cases. Conversely, accept-if-affordable
also has exact sample mean mu in 63 cases with budget>=2 in this particular toy,
despite a nonzero aggregate residual in every case; the cancellation is retained.
These examples do not prove a generic ranking of stopping rules or a learning
advantage. The identity concerns a fixed policy; changing RL policies require
history-conditional targets, not a single constant mu.

Future learning protocols must predefine whole-group eligibility and normalization,
log incomplete groups and all costs, and distinguish cost-endpoint performance
from a raw gradient estimand. The existing toy has fixed evaluation costs, so this
diagnostic does not explain its numerical reconstruction failure. No novelty or
empirical model evidence is claimed. See the
[exact boundary report](../overnight_exploration_20261113/budget_stopping_cpu_v1/REPORT.md).

### 6.4 Raw sequence scores and effective-action mapping

A separate exact finite gate extends the factorized action interface to variable
length, learned EOS, many-to-one canonical actions and independent parent fallback.
Two slots share five parameters while sampling independently. Across 27 policies
and 675 raw action pairs, outcome raw-score sums, Full and Sparse equal the analytic
gradient of the unconditioned fallback objective. Token-average scores, omitted
learned EOS scores and scores of canonical representatives fail at every point.
For one artificial length parameter whose true derivative is zero, these variants
have systematic nonzero expected gradients. Dropping invalid bundles also changes
the target, while zeroing an already-zero invalid component credit with a fixed
denominator leaves Full unchanged.

Sparse conditional mean and covariance identities hold toward both the correct
raw-sum Full and the biased token-average Full. They are therefore insufficient
implementation checks on their own. The induced effective-policy score is the
conditional expectation of raw score over all preimages, giving a Rao-Blackwell
identity in this finite example; canonical text replay is not that marginalization.
No implementable free LM marginal, Qwen numeric validation, novel estimator or
learning improvement is claimed. Full exact atoms and independent centered-moment
checks are released with the
[sequence report](../overnight_exploration_20261113/sequence_credit_cpu_v1/REPORT.md).

### 6.5 Residual prediction must face its cheap control

A further offline gate enumerates all G4 groups and deletion choices at the seven
cached binary policies. All 13 estimators match the analytic raw gradient within
4.95e-15; the archived O/F/S covariance matrices are reproduced. No predictor is
fitted. Residual prediction from factual returns reduces Sparse variance by
24.75–30.66%, but its nominal variance-times-evaluation product is 1.48–1.84 times
that of directly using the same factual returns without a deletion query.
RLOO-based prediction increases Sparse variance. State-table predictions charge
16 initial labels and retain the corresponding cheap baseline; oracle-scaled
deletion predictions pay the Full query cost. Favorable and unfavorable setup
amortization cases are both disclosed.

Planned group-horizon products and post-enumeration derived common-budget panels
are distinct. Shared state-selection noise can reverse a conditional-cost ranking,
while the historical changing-policy round-robin updates do not implement that
IID panel. Two-dimensional radial clipping is reported separately, without claims
about Qwen parameter clipping or AdamW. The evidence argues for stronger cheap
controls and calibrated query value, rather than establishing a learned residual
method or actual Harness improvement. See the
[complete residual gate](../overnight_exploration_20261113/residual_credit_cpu_v1/REPORT.md).

### 6.6 A fixed deletion-control coefficient and query value

Reading the same saved distributions, a further oracle check treats R-Y as a
zero-mean control for a cheap unbiased estimate Y. For fixed lambda and an
independent constant-rate query coin Q, Y+lambda*Q*(R-Y)/q preserves the population
gradient. Writing V0=trCov(Y), K=trCov(Y,R-Y), L=E||R-Y||² gives variance
V0+2lambda K+lambda²L/q. The unconstrained oracle coefficient -qK/L makes a
linear-cost variance product concave in q, with an endpoint minimum. A scalar
analytic counterexample shows that this endpoint conclusion fails with bounded
coefficients. Adaptive queries and hard-budget stopping are outside that result.

Even free oracle coefficients do not make factual/state queries worthwhile
against their cheap controls in the H64 conditional panel. RLOO can gain
1.30–7.02% against its own baseline, yet remains 1.77–2.29 times the cost product
of a fixed factual-return control. These optimistic bounds exclude calibration
cost and do not establish model learning or novelty. Complete limits and saved
quadratic plots are in the
[query-value report](../overnight_exploration_20261113/deletion_control_cpu_v1/REPORT.md).

### 6.7 Context-conditioned query subsets and stronger cheap controls

A further saved-moment bound allows both coefficients and query decisions to
depend on the four states before current actions. For a fixed cheap-estimator
family in each state, optimizing the coefficient gives conditional trace
V_s-q_s K_s²/L_s. With linear expected cost, the product is concave in each query
coordinate separately; an optimum exists among all 16 query subsets. It need
not be the all-query or no-query subset: an analytic zero-mean-control example
has products 4, 31/8 and 31/5 for none, one state and all states respectively.

The three existing control families yield 81 state-family maps. Across all seven
saved policies, five setup amortization horizons and two state-noise panels,
90,720 vertices are retained and 3,543,750 grid products are checked. Every one of the 70
panels has a no-query optimum when the cheap control receives the same oracle
state-family choice. This rules out a strict gain within the stated optimistic
family, not the value of counterfactuals in general. Calibration remains free,
any state-table use pays the entire inherited 16-label setup, and neither shared
neural geometry, hard-budget stopping nor changing-policy learning is modeled.
The result does not motivate training this query scheduler; it strengthens the
need for competitive cheap controls. See the [proof and saved-vertex audit](state_query_bound_20261114/REPORT.md).

## 7. Limitations, reproducibility and completion gaps

The action space, task distribution and reward are synthetic and tiny. Training has
only one complete round3seed, no significance claim, no OOD tasks, no cost-matched
learned real-harness benchmark and no direct parameter-gradient covariance measurement.
Frozen-model language-task diagnostics exist but contain no learning or transfer
evaluation. The three rounds
change multiple factors and cannot support single-factor cross-round attribution.
SDPA backward nondeterminism limits bitwise replication. Monitoring enumeration,
training conditions and wall time are separate accounting quantities. All historical
results and failures are preserved, and incomplete traces are disclosed.

The implementation, raw logs, exact-gradient arrays, source/dependency hashes and
adapter inventories are released without model caches, adapter weights or secrets.
The paper remains incomplete until a reviewed next protocol, differentiated method,
repeated cost-matched learning results and actual harness-task evidence exist.
Large experiments require explicit human authorization. The separately approved
three-seed protocol stopped after 16 updates and supplies no completed enlarged
comparison. Subsequent saved-array and tiny-graph checks did not load Qwen or train.
