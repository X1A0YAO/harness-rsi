# Evidence ledger — 2026-11-13

## 2026-11-15 bounded night package, no training

Source-based comparisons add STACKFEED, Cantante, CHILL-Harness, MultiPrompter and
HarnessX. CHILL explicitly uses offline paired-effect learning; HarnessX GRPO acts
on task-model trajectories. Historical overbroad no-learning/no-prior-art claims
are superseded; see ../overnight_exploration_20261115/RELATED_WORK_COMPARISON.md.

The authorized bounded zero-update probe completes64 new Executor requests/32
pipelines,1 load,3934 new tokens,425.221s,0 backwards/updates/retries/API. Eight new
task scores are6/4/5/5 of8 for D0R0/D0R1/D1R0/D1R1, all32 strict. D1R1 rescues1,
regresses2 versus H0; all16 duplicate-draft token comparisons match. Hindsight
oracle8/8 is not deployable fixed-policy performance. Known-table split sensitivity
is explicitly post-hoc, not a new final test. Source/result hashes and controller
cleanup are preserved in the night package. These eight tasks now become development.

Independent Fraction baseline checks verify factorization/parent/shared-gradient
identities and supply sequential, same-sample-fitting and missing-detach counterexamples.
They are not NF4 repairs. The 16-update worker has CPU integration only and remains
unexecuted; B-line GPU and new training are prohibited by the latest night instruction.
The bounded work package ends for morning acceptance; the paper goal remains incomplete.

## 2026-11-15 saved-grid and training-readiness refresh

The frozen utility pilot has query H0/H1/H2 correct11/9/10 of16 (200 total requests,
no updates). The later 72-request development grid has best fixed2/4 and hindsight
per-task3/4. See the linked reports in the manuscript; these do not show learning.
The saved-experience audit derives288 ordered comparisons from36 observations:
22 positive/22 negative/244 ties; positive comparisons cover only two known tasks.
All derived experience remains quarantined, with no independent validation.

The [saved-grid exact analysis](../bottleneck_diagnostics/saved_grid_credit_20261115_v1/execution/REPORT.md)
uses rational enumeration for a hypothetical uniform3x3 policy in six logits.
Outcome G2/Full marginal/Sparse marginal conditional traces are0.090534979/
0.047325103/0.109053498; costs2/5/3 fresh logical pipelines yield balanced120-budget
MSE0.001508916/0.001971879/0.002726337. Full lowers single-draw variance but loses
to Outcome under this specified cost model. Marginal baselines differ from the
historical None-deletion estimators; no neural or learning claim follows.

Full-upstream [CPU preparation v2](../bottleneck_diagnostics/upstream_vjp_preparation_20261115_v2/REPORT.md)
stops after21.647s at531820KiB RSS, exceeding524288KiB. The tiny engine records17
forwards/3 backwards/1 logit derivative, not Qwen calls. Full integration and GPU
checks are uncompleted. This is a CPU budget stop, not a demonstrated CUDA failure.
Historical3.97%/6.04% joint/reconstruction discrepancies do not by themselves
invalidate every direct training loss. No training or GPU run accompanies this
refresh. Pre-edit manuscript/ledger/route/readme snapshots are preserved in
saved_grid_credit_update_20261115; subsequent historical statements retain dates.

Current decision framework: [research route v2](../RESEARCH_ROUTE.md). The historical
failure chronology below is retained. Current evidence supersedes its earlier
pending-review status: the separately approved 98-update seed42 positive controls
completed, the later long run stopped after 16 updates, and the approved zero-update
path check completed without meeting its halving criterion. No long training has
resumed. Residual credit has a complete finite CPU gate; a learned cost-effective
predictor and any new learning experiment remain untested.

2026-11-14 evidence refresh: three later frozen-model task probes are now recorded
from saved artifacts. They contain real generations and task/interface observations,
but zero learned real-harness evaluation. The subsequently approved 16-request
factorial now completes: combined strict-ID gate4/4, zero task executions or updates.
Its interface result does not supply the missing learning/utility/transfer evidence.

This is the current claim register, not a declaration that an ACL paper is ready.
The latest empirical evidence is the saved local artifact, not earlier research intent.
No new training or reward queries were run to prepare this ledger.

| Claim | Current evidence | Status / limit |
|---|---|---|
| 1.7B QLoRA can run on the available 8GB GPU | Round1 hardware/gates/logs; subsequent complete adapters | Supported engineering feasibility; no capacity upper bound |
| Greedy reward can conceal policy changes | Round1 read-only exact enumeration vs greedy | Supported in four-state restricted-action toy |
| Clip+KL reliably improves S-CLOO | Round2 paired results: S3−S0 mean final J +0.000499, nAUC +0.002431; seed44 final regression | Not supported as a reliable improvement |
| O-RLOO, Full, Sparse share a population gradient | Round3 exact enumeration, maximum mean error1.915e-15; finite differences and840000 MC samples | Supported under prescribed independent action/rollout sampling, before optimizer transformation |
| Sparse random deletion adds noise relative to Full | Exact conditional expectation and covariance decomposition | Supported; does not mean biased expectation |
| Full has better learning per training evaluator budget | Seed42 F48 vs O144/S72 at576conditions: final J .091516 vs .154365/.112279, nAUC .079572 vs .103606/.095320 | Negative observed result; only one complete training seed |
| Better logit trace implies better parameter-gradient variance than Outcome | No measured shared Jacobian; trace order alone insufficient | Not supported |
| Full raw-gradient covariance is no greater than Sparse at fixed policy | Conditional expectation proof in CREDIT_VARIANCE_AND_RESIDUAL.md | Mathematical refinement; no numerical parameter-variance reduction factor measured |
| Shared saved-gradient geometry preserves Full's idealized cost advantage at theta16 | CPU finite-support proxy: balanced variance×nominal cost O 245.906 / F 33.374 / S 287.079 | Fixed saved linear map only; not measured finite-precision neural covariance, not a historical F48 endpoint or learning advantage |
| Correct gradients imply better AdamW/clipped learning | No such theorem; actual budget pilot contradicts the naive implication | Not supported |
| Proposed residual-credit estimator improves learning/cost | Complete finite CPU identity/cost gate; simple factual/RLOO/state predictions face stronger cheap no-CF controls; no learned surrogate experiment | No learning advantage established; do not treat outperforming Sparse alone as sufficient |
| Tuning a fixed deletion-control coefficient makes queries worthwhile | Saved-array oracle bound: H64 factual/state families still lose to their own cheap controls; RLOO's small optimistic gain loses to fixed Outcome_factual | Restricted scalar-family bound only; calibration cost excluded, not a trained method or general impossibility result |
| State-conditioned query scheduling rescues the tested control families | 90,720 vertices over 81 state-family maps, 16 query subsets, seven policies, five H and two panels; all70 optima use no queries against equally flexible cheap oracle | Negative within this saved-moment/linear-cost family; not a neural training result or universal no-query theorem |
| Full/Sparse identity validates any sequence-score implementation | 27 finite sequence policies: HT identity holds for both raw-sum and biased token-average Full | False in general; same estimator mean does not identify the correct policy-gradient target |
| Whole-component credit survives variable length and independent fallback | Exact raw-sum/EOS/effective-mapping gate, 675 artificial pairs; shared five-dimensional parameter scores | Supported for stated finite policy; no actual Qwen/KL/PPO validation or training evidence |
| Fixed model can execute a draft/review language-task probe | Three saved probes, 76 generations plus 4 sequence replays; first controller failed closeout, later two complete | Limited engineering and task observations; no learned policy comparison or independent three-seed evidence |
| Existing pilot query demonstrates held-out task-family transfer | Request ID inventory: eight pilot IDs from official train, four used as query; 64 candidate official-test IDs not in recorded generation ID lists | False; development evidence only. No pretraining decontamination, arbitrary-prompt isolation or OOD claim |
| Prompt/interface fixes already establish usable proposals | Copied-sentence deletion raises raw diversity, strict operation IDs accept 1/4, numeric-only accepts 0/4 | No useful proposal improvement established; accepted IDs not task-evaluated, strong output confounds remain |
| Menu/footer changes improve strict-ID compliance on frozen streams | Subsequent16-request REAL factorial: original1/4, each changed cell4/4; paired RNG; combined non-BASE choices in both slots | Supported descriptive interface result on four streams/seed42 only; no operation task utility or learned improvement |
| Method improves real Harness / coding tasks / OOD generalization | Frozen-model task diagnostics only; no cost-matched learned-harness or transfer comparison | Missing |
| Novel ACL-level method or publishable empirical result | Prior baselines overlap; synthetic learning evidence, frozen-model interface probes, one complete round3 seed | Not established |

## Frozen empirical sources

- [Round1 diagnosis](../round1_results/DIAGNOSTIC_REPORT.md), [report](../round1_results/REPORT.md).
- [Round2 reviewed findings](../round2_ppo_kl_pilot/REVIEWED_FINDINGS.md), [paired effects](../round2_ppo_kl_pilot/paired_effects.json), [audit](../round2_ppo_kl_pilot/AUDIT.json).
- [Round3 exact gradient moments](../round3_credit_assignment/gradient_exact.json), [MC checks](../round3_credit_assignment/gradient_mc.json), [policy/cache hashes](../round3_credit_assignment/policy_points.json).
- [Round3 complete learning results](../round3_credit_assignment/learning_results.csv), [paired results](../round3_credit_assignment/paired_results.json), [combined audit](../round3_credit_assignment/AUDIT.json), [interruption](../round3_credit_assignment/INTERRUPTION_STATUS.json).

Round3 training completed3smoke+5main runs for seed42 (372updates/2400training conditions).
The partial seed43 run adds46observed updates/184conditions, yielding418/2584observed overall.
These partial observations do not constitute an additional complete seed.
Round3 original preservation audit covers774historical files. Monitor enumerations are
separate from the prescribed training-condition budgets. Do not label equal conditions as equal GPU compute.

Cross-round comparisons change K, advantage normalization and state sampling; they do
not isolate Clip, KL, credit, training duration or model capacity. The prior draft's
claim that credit-informed training should outperform outcome-only is a hypothesis,
not a result. Historical literature claims of an unoccupied niche are not renewed here.

[Read-only recount](VERIFIED_EVIDENCE.json) confirms48/48raw gradients exceeded norm1
in both F48and S48, versus46/48in O48. This is direct evidence of frequent nonlinear
optimizer preprocessing, not a causal explanation of the performance gap. It adds
no new training or reward samples and hashes the original numerical inputs.

The same recount verifies that each of the five complete arms improves only4of8
state-component correct-action probabilities. For every arm, PROMPT's probability
of output0increases in all four states. This is compatible with a common response
preference rather than reliable conditional rule learning. It does not exclude some
conditional improvement (the contrast also changes), or identify a capacity limit.

Publication note: root PUBLICATION_MANIFEST.json identifies the first complete pilot
snapshot (commit d7f0260). The later goal/route update is a separate additive commit
with paper/ROUTE_V2_MANIFEST.json; the old publication manifest is historical, not a
claim that mutable research documents can never change.

## Work remaining before paper completion

1. Researcher review of interrupted pilot and the next precise protocol.
2. A clearly differentiated method and novelty check against primary sources.
3. Repeated matched-cost learning evidence; any additional runs need an approved scope.
4. Actual harness-edit task, frozen executor, train/validation/test split, leakage checks,
   outcome/search baselines and an OOD evaluation. None are implemented or approved here.
5. End-to-end cost accounting including critic learning, extra evaluations, inference,
   monitoring and wall time; no oracle labels credited as free method information.
6. Complete manuscript, reproducibility package and claim-by-claim verification.

No additional large-scale experiment has started and the stopped long run has not
resumed. No paid APIs are used. The overarching paper goal remains active.

## Latest completed mechanism evidence

- [Positive controls](../bottleneck_diagnostics/resume_seed42_v1/REPORT.md): CE48
  improves all 8 correct probabilities, final J 0.279333; Exact-J48 gives J 0.320746 with
  only 5 of 8 improved. Neither passes the all-pair high-confidence criterion.
- [Stopped long run](../bottleneck_diagnostics/optimizer_history_execution_v2/REPORT.md):
  seed42 Exact-J completes 16 updates and stops at the frozen reconstruction gate;
  no complete CE/Exact-J pairs or valid nonzero-history comparison.
- [Approved three-path check](../bottleneck_diagnostics/backward_scaling_probe_v1/REPORT.md):
  before/after-backward weighting mismatch 3.97%/6.04%; reduction 34.26% does not meet
  the prespecified halving signal. Zero parameter updates; loading/audit success
  does not imply scientific criterion success.
- [Fixed-vector signs](../bottleneck_diagnostics/response_robustness_cpu_v1/REPORT.md):
  all 8 Cauchy intervals exclude zero, including two negative XOR entries at theta16.
  This does not validate finite responses or arbitrary-weight Jacobian reuse.
- [Credit/geometry proxy](../bottleneck_diagnostics/credit_geometry_proxy_cpu_v1/REPORT.md):
  shared geometry does not remove Full's idealized balanced-state cost advantage
  at this point. A norm-aware parent oracle is only 3.18% better than Outcome before
  paying for its information. The single Exact-J mismatch is not a uniform bound
  for random credit weights. Actual neural estimator covariance remains unmeasured.

The later failure history below records what was known at each stopped attempt;
statements such as pending approval or no later loading in those entries are
historical and must not be read as the current execution state.

## Approved positive-control attempt: loading failure, no learning evidence

On2026-11-13the researcher approved the frozen98-update seed42 diagnostic. Its only
execution ended during checkpoint loading with Bus error (timeout child135, outer
tool1); zero gate/main updates and no policy monitor points exist. The kernel log
records fatal signal7. Both cached weight shard SHA256s match content addresses;
the loading fault's root cause remains unknown. The original RUNNING manifest is
stale, not proof of a live process. See [the failure report](../bottleneck_diagnostics/REPORT.md)
and separate EXECUTION_STATUS.json. No automatic retry was performed. This does not
resolve conditional expressibility, RL variance, capacity, or transfer questions.

Read-only follow-up checks all311checkpoint tensors against the shard index, shape
byte sizes, contiguous offsets and file bounds; these pass. The installed
safetensors0.8.0matches the historical round1/round3dependency records. These checks
do not verify runtime mmap or GPU behavior. A separate, unexecuted load-only proposal
and CPU admission tests are in bottleneck_diagnostics/load_diagnostic_v1/REVIEW.md;
no model reload, cache migration or additional training has occurred in that follow-up.

Subsequently, the researcher explicitly approved the separate load-only protocol
("批准该加载诊断，不训练"). All threeCPU full-file/hash probes passed and a4.08GB
native ext4copy was verified. The oneGPU initialization attempt then raised CUDA OOM
in Transformers caching_allocator_warmup before any policy forward or training.
Its message reports1.60GiB requested with6.90GiB free, plus a physically impossible
non-PyTorch usage figure; that figure is not accepted as measured memory use.
No retry occurred. This establishes a captured allocation failure, not the original
SIGBUS root cause or a model-capacity bound. See load_diagnostic_v1/REPORT.md and
EXECUTION_AUDIT.json; the audit PASS concerns failure accounting, not model success.

Further read-only source inspection: the installed Torch git commit formats the
NVML process memory field directly. NVIDIA documents an unavailable WDDM value;
formatting unsigned64(-1)asGiB reproduces17179869184.00exactly in aCPU check. This is
consistent with a sentinel-display explanation, not measured hidden memory, and
does not explain the allocation failure. No rawNVML return was captured from the
failed process. Primary-source links and an unexecuted minimal allocator contrast
are recorded in bottleneck_diagnostics/allocator_probe_v1/REVIEW.md; no newGPU or
model call accompanies this source investigation.

The researcher subsequently approved the minimal allocation contrast only.
Both native-backend configurations (expandable_segments False/True) passed64KiB,
64MiB and1640MiB allocation, zero-write, synchronization, endpoint checks and release
in two fresh sequential processes. Sixexplicit requests, no models or training.
Thus the minimal test did not reproduce OOM and provides no observed False/True
failure contrast. It is not a matched replay of the earlier float16 model warmup:
dtype, prior small allocations and library context differ. The failure root cause
remains unresolved. See allocator_probe_v1/REPORT.md and its saved execution audit.

After verifying the researcher's new standing small-scale authorization, one
instrumented native-path load reproducedOOM during the original warmup at exactly
860287488float16elements (1720574976bytes), with zero preceding tracked CUDA
allocation/reservation at the observed call. The function's allocation arguments
were delegated unchanged. A separately frozen two-process exact first-allocation
contrast passed for both expandable_segments False/True. Thus the isolated request
can succeed; the observed failure remains specific to the tested model-loading
context, without an identified causal mechanism. No model forward, reward monitor,
backward or training update occurred. See warmup_trace_v1/REPORT.md and the joint
DIAGNOSTIC_AUDIT.json. Authorization policy is in AUTHORIZATION_UPDATE_20261113.md.

A single separately budgeted optional-warmup bypass did not restore loading: it
failed during bitsandbytes weight transfer on a24MiBrequest, with no policy forward
or update. Windows Resource-Exhaustion-Detector event2004records critical system
commit pressure near all four loading failures; recorded charge is about99.64%of
the74.296GBlimit, leaving251–256MiB. This is direct evidence of host resource pressure
and repeated temporal association, not an intervention proving sole CUDA causality.
See warmup_bypass_v1/REPORT.md,raw events and AUDIT.json. No apps were terminated,
pagefiles changed, or OS restarted. A conservative12GiBhost-commit-headroom admission
check is added before any further model load; it is not a measured minimum or success guarantee.

## Exact component-allocation ceiling — 2026-11-13

The bounded CPU diagnostic in credit_allocation_diagnostic_v1 reuses all seven
frozen policies. It independently reproduces O/F/S covariances (maximum absolute
error 7.286e-17) and validates unbiased state-fixed and parent-conditional oracle
importance sampling. Parent-oracle sampling removes only 1.92–24.50% of uniform
Sparse's conditional trace, leaving 4.36–16.07 times Full's trace. It removes
2.04–29.63% of the *extra selection* noise. These are different denominators.

The scope is independent single-component Horvitz–Thompson sampling in relative
logit coordinates before optimization, not a bound on residual control variates,
correlated selections or all one-query methods. Parent-oracle information is not
available for free; nominal cost products are optimistic. Even under this favorable
accounting, parent-oracle conditional cost beats Outcome only at the two seed42
endpoints, not the initial point or seed43/44 endpoints. Full is cheapest by the
conditional variance-times-cost metric at all seven points.

An additional IID uniform-state, eight-coordinate diagnostic reverses that cost
ordering: Outcome has the lowest total variance-times-cost at all seven points.
Historical training used balanced round-robin states, so this hypothetical state
design is explicitly NOT an explanation of its learning gap. Fixed-policy balanced
four-state averaging recovers the conditional cost comparison. The report records
all per-state moments, allocations, validation hashes and paired endpoint results.
Zero model loads, GPU calls or training updates; 336 counted deterministic toy
reward calls validate semantics, not new Executor evaluations. This evidence lowers
the priority of allocation-only modifications without establishing an alternative
method, neural learning improvement or real Harness transfer.
