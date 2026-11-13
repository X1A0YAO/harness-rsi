# Codex Task: Harness-RSI S-CLOO PPO-Clip / KL Stabilization Pilot

**Scope:** Modify the *existing local WSL2 training project* created during round 1, preserving all telemetry, logs, checkpoint compatibility, and the original files. Run only a bounded **synthetic** follow-up pilot. No external/paid Executor API calls and no ACL-scale experiment.

## Background and hypothesis

The completed Round-1 diagnostic found: initial exact expected return `J=0.074675`; outcome-only at 48 rollout updates improved to mean `J=0.093837` (3 seeds); sparse component-LOO at 24 rollout updates fell to mean `J=0.061002`. S-CLOO exhibited confidence collapse toward a fixed incorrect action in some runs. The objective here is to test whether **PPO-style clipping and a frozen-reference KL penalty** mitigate this collapse, without changing the action space, reward, or Proposer model.

Do **not** claim these mechanisms can improve performance before observing results. This is an empirical test. The results apply only to a four-state, two-binary-action environment, not real harness edits.

## 1. Before modifying anything

1. Inspect the actual repository: `harness_rsi_4060_smoke.py` (potentially instrumented since the original copy), the current round-1 code, `REPORT.md`, `DIAGNOSTIC_REPORT.md`, and original `metrics.jsonl` schema. If any required file is absent, request it rather than reconstructing unknown work.
2. Preserve the original implementation. Create a **separate version or new training entry point** (suggest `harness_rsi_ppo_kl_pilot.py`) and show a small diff. Do not overwrite prior reports or checkpoints.
3. Record model revision and the existing environment (Qwen3-1.7B, BF16 NF4 QLoRA rank 8/alpha 16, `q_proj,v_proj`, AdamW lr `1e-5`, max grad norm 1.0, G=4). Keep those fixed.
4. No new large model downloads, no changes to reward/prompt/action semantics, no system driver changes, no GLM/OpenAI API calls.

## 2. Mathematical interface and PPO objective

Keep independent factorized actions: `pi(e_0 | s,c_0) * pi(e_1 | s,c_1)`. Each rollout bundle `i` has two independently sampled binary component edits. For S-CLOO, uniformly choose exactly **one** component index `J_i`, evaluate its deletion, and compute

`A_CF[i,J_i] = (R(B_i) - R(B_i \ {e_J_i})) / 0.5`.

For the outcome-only baseline, broadcast the existing group-normalized outcome advantage `A_out[i]` to each component, preserving its present semantics. Do not call this full, official TRL GRPO: this is a controlled **factorized PPO-style** custom loss on a restricted action space.

After sampling a group of G=4 bundles at policy `pi_old`:

- Store the **detached** `old_logp[i,j]` of each sampled component action, from the **same policy that sampled it**.
- Freeze the `old_logp` and all returns/credits during K optimization epochs on that group.
- At optimization epoch `k`, recompute current `logp_new[i,j]`; define ratio `rho[i,j]=exp(logp_new[i,j]-old_logp[i,j])`.
- For any active action with advantage A, define:
  `surrogate(rho,A) = min(rho*A, clamp(rho,1-eps,1+eps)*A)`.
- Outcome loss: `-(1/G) * sum_i sum_j surrogate(rho[i,j], A_out[i])`.
- S-CLOO loss: `-(1/G) * sum_i surrogate(rho[i,J_i], A_CF[i,J_i])`.
- Optional KL penalty on *both components*, independent of selected J:
  `beta * mean_j KL(pi_new(.|s,c_j) || pi_ref(.|s,c_j))`.
- `total_loss = policy_loss + kl_loss`. Apply grad clip and optimizer step after one loss backward per epoch.

**IMPORTANT:** `eps=None` or a boolean flag means **no ratio clipping**; do *not* use `eps=0` to represent the unclipped control. Even no-clip arms must use the same `K` optimization epochs for a clean ablation.

## 3. KL reference and 8GB constraints

- `pi_ref` must be the **frozen initial policy** from before this experiment, not the changing `pi_old` and not the immediately previous updated policy.
- This synthetic environment has only four distinct `(x,y)` states and two components, so precompute and cache the initial two-token action probabilities `pi_ref(0/1|state,component)` for **all eight state-component pairs** once, with no gradients. All experimental arms use exactly the same reference probabilities.
- Compute analytic categorical KL over the **restricted action distribution {0,1}** using float32/float64 log-softmax for numerical stability; average over the two components. This is not full-vocabulary language-model KL: describe it precisely.
- KL must be differentiable through current policy logits; reference tensors stay detached. No duplicate large reference model on GPU.
- If later replacing this toy model with an SFT checkpoint, the reference should be the matching frozen SFT policy, not the underlying base with adapters disabled.

## 4. Pre-registered pilot hyperparameters and controls

| Parameter | Value |
|---|---|
| Model | `Qwen/Qwen3-1.7B` fixed revision as round 1 |
| QLoRA / optimizer | unchanged from round 1 |
| Group size | G=4 |
| Rollout groups per run | 24 |
| Optimizer epochs per rollout group | **K=4** for *all* arms (96 optimizer updates/run) |
| Clip epsilon | `0.2` when enabled |
| Frozen-reference KL beta | `0.02` when enabled; otherwise 0 |
| States | deterministic **balanced round-robin** over 00,01,10,11, with a fixed order for each seed |
| Seeds | start 42, then 43 and 44 only if initial gate passes |
| Primary metric | exact four-state expected reward J, monitored after 0, 4, 8, 12, 16, 20, 24 rollout groups |
| GPU budget | one RTX 4060 Ti 8GB; sequential loading; no vLLM |

**Ablation matrix:**

| Arm | Method | Clip | Frozen-reference KL |
|---|---|---|---|
| S0 | sparse S-CLOO | off | 0 |
| S1 | sparse S-CLOO | epsilon=0.2 | 0 |
| S2 | sparse S-CLOO | off | beta=0.02 |
| S3 | sparse S-CLOO | epsilon=0.2 | beta=0.02 |
| O0 | outcome-only | off | 0 |
| O3 | outcome-only | epsilon=0.2 | beta=0.02 |

All arms must start from identical initial model policy and identical state schedule. All use K=4. Compare S1 vs S0 (clip effect), S2 vs S0 (KL effect), S3 vs all three (interaction), and S3 vs O3 (method comparison subject to different advantage scaling). This is a **stability ablation**, not a clean estimate of algorithmic superiority because outcome advantages are group-normalized while S-CLOO credits are not.

Evaluator-condition accounting per 24 rollout groups: S* arms `24*4*2=192` (full and one deletion per bundle); O* arms `24*4=96`. Additional optimization epochs reuse the **same** rollout returns and must **not** incur new evaluator-condition costs. Track both evaluator conditions and GPU time.

## 5. Required correctness gates

**Before any 1.7B training:**

1. Pure-function unit tests for signed-advantage PPO clip: positive and negative A, ratios below/inside/above bounds, plus numerical finite differences away from nondifferentiable boundaries.
2. KL unit tests: `KL(pi_ref||pi_ref)=0` (within tolerance), `KL>=0` up to numerical tolerance, and correct nonzero gradient when policies differ.
3. On a frozen policy, with beta=0 and one optimization epoch **before any optimizer step**, clipped and unclipped policy losses/gradients must agree (ratio=1). With K>1, log and check the actual *post-first-epoch* ratios; a clip fraction of zero throughout implies the experiment did not exercise clipping, even if the flag is on.
4. Verify no new rollout calls within K epochs; old_logp remains detached/frozen. Ensure no KL gradient reaches the reference cache.
5. Confirm S-CLOO deletes one uniformly sampled component with inverse propensity 2, never broadcasts this edit-specific advantage to the other component, and preserves `None` deletion semantics.
6. Confirm all arms share the state schedule, model revision and initial policy; separate RNG streams for states, proposal draws, and deletion index. Preserve outcome baseline's existing group normalization.
7. Validate analytic exact J against enumeration for a few synthetic policies. Track that the objective at initialization matches the round-1 reference J≈0.074675, acknowledging minor numerics.

**GPU gate:** First run two rollout groups for S0 and S3, verify finite losses, stable VRAM, correct ratios/clip fractions, KL trend, and **16 evaluator conditions for each arm** (2 groups × 4 bundles × 2 conditions). If clip fraction remains 0 in S3, record this; do not silently change epsilon or learning rate. If NaN, repeated OOM, or reference leakage occurs, stop and report.

## 6. Logs, report and constraints

For each rollout group and each PPO epoch, log:

- exact J, each state's expected reward, q0/q1 correct probabilities, mean entropy;
- `ratio_min/max/mean`, fraction of active-action ratios outside `[1-eps,1+eps]`, **effective objective-clipped fraction accounting for the sign of A**, KL to frozen reference in nats;
- raw and clipped gradient norm, loss, nonfinite check, policy-advantage RMS;
- action counts, selected deletion index, state schedule, evaluator conditions;
- elapsed training time and peak CUDA allocated/reserved memory.

Save outcomes in a **new** directory such as `round2_ppo_kl_pilot/` including `METHOD.md` (formula and caveats), machine-readable per-epoch metrics, `COMPARISON.md` (tables and J-vs-evaluator-conditions curves), and a `RUN_COMMANDS.md` with exact commands and environment versions. Do not overwrite Round-1 artifacts or adapter weights.

Primary readout is **area under exact-J-versus-evaluator-budget**, plus final J and state-wise correctness/entropy. When comparing arms with different condition counts, plot against actual count and avoid claiming budget matching where unsupported. Three seeds are a *pilot*, not confirmatory significance.

**After first seed 42:** If correctness gates fail, stop. If they pass and the run fits available time, repeat 43/44 without altering parameters. If clipping never activates, state explicitly that the clip factor was a null intervention and ask the human researcher before any epsilon/epoch change. Do not tune based on the test seeds, claim an ACL result, or begin real Executor integration.

**Final Codex handoff:** list which arms actually ran, numerical evidence on exact J, whether clipping was active, whether KL constrained drift, all deviations/errors, and a **GO / MODIFY / STOP** recommendation. The human researcher will decide the next experiment.
