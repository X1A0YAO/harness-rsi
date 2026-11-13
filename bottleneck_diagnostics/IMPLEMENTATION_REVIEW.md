# Bottleneck diagnostic implementation — review package v1

**CPU checks passed; GPU gate and positive controls have not run.** This package
implements the two extra-information diagnostics from
[the proposal](../paper/BOTTLENECK_DIAGNOSTICS_PREREG.md). It does not authorize them.
The paper goal remains incomplete, and this is not a new method performance result.

## Concrete scope awaiting review

| Stage | Objective | Optimizer updates | Starts from |
|---|---|---:|---|
| CE gate | correct-label mean CE over all8state/component pairs | 1 | initial policy |
| CE main | same CE | 48 | exact restored initial LoRA tensors; fresh AdamW |
| Exact-J gate | negative uniform4state exact expected return | 1 | initial policy |
| Exact-J main | same exact J | 48 | exact restored initial LoRA tensors; fresh AdamW |

Seed42only, unchanged Qwen3-1.7B revision/NF4/BF16/QLoRA r8 alpha16 q_proj/v_proj,
AdamW lr1e-5and global norm cap1. No PPO Clip, KL, seed sweep, model-size sweep,
real Harness, paid API or automatic retry. Hard cap98updates, including gates.
The implementation additionally imposes a30-minute whole-process timeout; this is
a proposed execution stop rule, not a benchmark runtime claim.

Each optimizer update uses all8differentiable forward graphs and one combined model
backward/step. If the graph does not fit, stop instead of changing precision or
accumulation. The CPU tests do not establish 8GB feasibility. A live gradient check
to the logits precedes each full model backward; its extra time is part of wall time.

At initialization and every4main updates, plus final (gate:0and1), report every
state's correct probabilities, output probabilities, entropy, exact J, minimum q
and both components' conditional discrimination. A success checkpoint requires
all8q>=0.80and J>=0.58. Continue to the fixed48updates even if it is reached early;
report the first qualifying monitored checkpoint and final state separately.

## What was verified without Qwen/GPU

-10CPU logit tables: seven historical cached policies plus uniform, synthetic and
 extreme logits;320central finite-difference coordinates across both objectives.
- Loss values and exact-reward gradients checked against explicit joint-action reward
 enumeration, plus analytic CE/expected-return gradients and averaging factors.
- Invariance to adding a constant to a binary-logit pair, descent-direction signs,
 and propagation through a shared synthetic linear parameter Jacobian.
- A high average J does not hide a failed state/component in the success criterion;
 a common output preference has zero conditional discrimination.
- Fixed seed/run order/update caps, existing-output refusal, mismatched/unapproved
 record rejection, and rejection before importing Torch/GPU runtime in a fresh child.

Maximum finite-difference error:2.8391e-11; maximum reward-enumeration value/gradient
error:9.7145e-17. See validation_20261113_a/CPU_GATE.json and VALIDATION_REPORT.md.
The test log retains a harmless requires-grad-to-scalar warning in assertion-only
code; no optimization/model step occurs in these tests. GPU behavior and diagnostic
success remain unmeasured. The post-contract check additionally verifies a real
`approved:false` record is rejected before Torch import, with the current plan present.

## Admission and immutable execution

RUN_CONTRACT.json freezes the exact source/proposal hashes and CPU gate hash. Its
state is PENDING_HUMAN_APPROVAL. `--check-plan` validates this without importing Torch.
An approval record must match its SHA256, run ID and98-update cap, and reference an
actual explicit human approval. The record is an audit mechanism, **not a substitute
for consent or a cryptographic proof of it**. Do not create `approved:true` merely
because the long-term goal is active or an automatic continuation arrived.

No approved record has been created. The DENIED_APPROVAL_TEST_ONLY.json fixture is
explicitly false and cannot authorize execution. Exact reviewable contract hash:
`64de40de4863e58ab43091c747635269626e2b3a6f58fc0dc7f1920cffed7903`.

Only after the researcher approves this scope may the operator create the truthful
approval record and invoke `launch_approved.sh <record>`. It uses the existing offline
cache, no downloads, a new immutable run directory, one fresh AdamW per stage, and
an exit-code-capturing Bash wrapper. Any NaN, source/dependency mismatch, CUDA failure,
OOM, failed gradient gate, interruption or timeout stops the whole sequence. No rerun
is permitted by this contract. Source changes require a new validation and review.

## Accounting and interpretation

If all stages finish, there are784optimization forward-pairs and240monitor
forward-pairs,1024in total;480CPU monitoring reward enumerations;98full model backwards
and98logit-only validation derivatives. Prompt-input token counts, wall time and
peak allocated/reserved VRAM are logged. Model loading and final saves are separately
visible in process/summary time. Tokenization-only work is not counted as a model forward.
Oracle labels and reward structure are disclosed; `sampled_training_evaluator_conditions`
is null, **not zero-cost algorithm performance**. Do not compare this directly with
the previous192/384/576training-condition labels.

Both controls passing would establish finite-budget expressibility under extra
information, not identify why sampled RL struggled. Either failing would not prove
a model-capacity limit. Neither outcome establishes transfer or approves the next
phase. The frozen-proposer search baseline and real-edit task requirements in
RESEARCH_ROUTE.md remain outstanding.
