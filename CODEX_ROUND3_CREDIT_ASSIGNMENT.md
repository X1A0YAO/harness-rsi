# Codex Task: Round 3 — Does Component Credit Help? Full-LOO vs Sparse-LOO vs Outcome-RLOO

**Owner:** human researcher; **execution:** existing local RTX 4060 Ti 8GB / WSL2 Harness-RSI project. This is a narrowly bounded **synthetic algorithm-mechanism experiment**, NOT real Harness-RSI, a SWE-bench run, or an ACL confirmation. Do not invoke paid APIs, upload adapters/keys, or expand the experiment unilaterally.

## Motivation and hypotheses

Round 1 showed a valid QLoRA training loop but poor S-CLOO learning at K=1, with the old greedy metric masking policy changes. A subsequent diagnosis established exact restricted-action expected return. Round 2 used K=4 and balanced state sampling: even **S0 with neither PPO Clip nor KL** improved the final exact J to approximately 0.120854. Clip/KL gave only small/inconsistent additional changes; effective PPO clipping was under ~1% of active actions. **Do not attribute cross-round improvement to one change.**

This experiment isolates three questions:

1. Does a component leave-one-out baseline reduce gradient-estimation error versus an outcome-only baseline?
2. Does evaluating just one randomly selected component destroy a useful part of Full-LOO's information?
3. Does any estimator advantage translate into better *learning-versus-evaluator-budget* on this toy environment?

The design is related to action-independent control variates / COMA and REINFORCE leave-one-rollout-out (RLOO). It does not claim counterfactual policy gradients are novel in themselves.

## 0. Preserve history and inspect local project

1. Locate current instrumented code, the Round-1 and Round-2 metrics and `DIAGNOSTIC_REPORT.md`, `COMPARISON.md`, `REVIEWED_FINDINGS.md`. Preserve all previous source, weights, results and checkpoint metadata; do not overwrite them. If the relevant files are missing, stop and ask for the correct project path.
2. Create a new entry point/module or minimally scoped branch for this experiment, and a **new output directory** `round3_credit_assignment/`.
3. Use exactly the previous fixed Qwen3-1.7B revision, 4-bit NF4 double quant, BF16, QLoRA rank8/alpha16, q_proj/v_proj, AdamW learning rate 1e-5, max_grad_norm=1.0, group size G=4, one NVIDIA 8GB GPU. Confirm initial policy J≈0.074675 before training.
4. Keep current binary component prompts, two independently sampled edits, deletion represented by `None` (NOT the valid action 0), and reward function unchanged. Maintain balanced round-robin state sequence, with seed-controlled permutations and separate state/action/deletion RNG streams.
5. **Disable PPO ratio clipping and frozen-reference KL for every primary arm. Use exactly K=1 on-policy optimizer step per freshly sampled rollout group.** Do not reuse an old rollout after an optimizer update. This is required to keep the score-function-gradient interpretation clean. Round-2 K=4 remains historical context only.

## 1. Three primary estimators — mathematical definitions

For a fixed state `s`, a sampled bundle is `B_i=(e_i0,e_i1)` with the factorized joint policy `pi(e_i0|s,c0)*pi(e_i1|s,c1)`. For group size G=4 let `R_i=R(B_i)`.

**O: outcome-RLOO (unbiased, NOT group-std-normalized GRPO).**

`A_i^O = R_i - (sum_{k != i} R_k)/(G-1)`.

Use this same advantage with the score of **each** component action in bundle i:

`g_O = (1/G) * sum_i sum_{j=0,1} grad log pi(e_ij|s,c_j) * A_i^O`.

The leave-one-rollout-out baseline is independent of bundle i, unlike a sample mean containing its own reward.

**F: full component leave-one-out.** Evaluate *both* deletions per bundle:

`A_ij^F = R(B_i) - R(B_i \ {e_ij})`.

`g_F = (1/G) * sum_i sum_j grad log pi(e_ij|s,c_j) * A_ij^F`.

**S: sparse component leave-one-out.** For every bundle draw `J_i ~ Uniform({0,1})`, with independent/logged deletion RNG and `p=0.5`; evaluate **only** that deletion:

`A_i^S = [R(B_i) - R(B_i \ {e_i,J_i})] / 0.5`.

`g_S = (1/G) * sum_i grad log pi(e_i,J_i|s,c_{J_i}) * A_i^S`.

**Important:** For the one-step objective, all three estimators have the same ideal population expected gradient when actions and rollouts are sampled independently. The comparison is **variance / finite-sample learning**, not a claim that component deletion changes the expected objective. Do not apply group standard-deviation normalization to O or S/F in the primary comparisons. Add a separate optional historical-style GRPO control only after primary gates if the human researcher approves.

All three arms use the same optimizer, same gradient norm clipping, and the same loss scaling implied by `(1/G)`; do not introduce a method-specific arbitrary multiplier or KL/ratio clipping.

## 2. Stage A (NO GPU training): exact gradient oracle and estimator variance

This environment has four states and two binary actions. For each state, let `t_j` be the correct binary value, `q_j` the policy probability of choosing it, and `z_j` the logit for `action=1` relative to `action=0`.

`J_s = 0.7*(q_0 + q_1) - 0.7 + 0.25*q_0*q_1`.

`dJ_s/dz_j = (2*t_j - 1) * q_j*(1-q_j) * (0.7 + 0.25*q_{1-j})`.

First verify this oracle against exact enumeration of all four joint actions and central finite differences. Use frozen initial and, where locally available, prior Round-2 S0 and S3 policy probabilities as **fixed policy points**; never train them in this stage. Obtain policies from the existing adapter/inference cache and record exact hashes. If adapter access requires GPU for frozen forward inference, that is allowed, but there must be no backward/optimizer use.

Then enumerate the complete distribution of **G=4 independently sampled bundles** for one fixed state:

- Each bundle has four possible joint actions. Thus there are `4^4=256` ordered groups.
- For S, enumerate the extra `2^4=16` independent deletion-index configurations per group, totaling 4096 configurations per state.
- For O and F, the group action enumeration alone suffices.
- Form the **two-dimensional action-logit gradient estimator** for each method using the Bernoulli score `a_j-p_j(action=1)` and the formulas above. Compute its exact expectation, 2×2 covariance, trace variance, squared bias versus the oracle, mean-squared error, and mean estimated-gradient cosine versus the oracle (define zero-vector handling explicitly). Compute all values with probability weights, not empirical frequency counts.
- Combine four states with a prespecified **uniform state distribution**. Report both per-state and uniform-aggregate metrics; be careful that per-state sampling variance and state-selection variance are different.
- Verify Monte Carlo simulation with at least 10,000 seeded synthetic estimator samples approaches the exact calculation (tolerance justified from the measured variance), without executing the LLM or calling an API in each simulation.
- Analytical/MC self-tests must pass. Confirm each estimator's mean matches the same oracle gradient within numerical tolerance. **STOP** on bias or implementation mismatch; do not begin training.

**Scope qualification:** This exact oracle measures **logit-space** gradient quality for the restricted binary actions. The full Qwen/LoRA parameter gradient also includes a shared Jacobian across states and components; do not claim identical parameter-space variance without measuring that Jacobian or parameter gradients.

Write `round3_credit_assignment/GRADIENT_ORACLE_REPORT.md` with methods, unit tests, tables and plots. Do not infer method superiority from this report alone: optimization dynamics still matter.

## 3. Stage B: on-policy learning pilot with both equal-step and equal-evaluation controls

First run a small GPU gate: seed 42, `G=4`, four rollout groups for O/F/S, K=1, confirming finite loss/gradient, active action weights, expected evaluator condition counts and initial adapter hashes. No GPU process may silently fall back to CPU. Record memory and wall time. Do not overwrite previous runs.

If Stage A and GPU gate pass, use the following **pre-registered** primary arms:

| Arm | Estimator | Rollout groups | Optimizer updates (K=1) | Synthetic evaluator conditions |
|---|---|---:|---:|---:|
| O48 | outcome-RLOO | 48 | 48 | 192 |
| S48 | sparse component LOO | 48 | 48 | 384 |
| F48 | full component LOO | 48 | 48 | 576 |
| O144 | outcome-RLOO budget control | 144 | 144 | 576 |
| S72 | sparse component LOO budget control | 72 | 72 | 576 |

Cost formula with G=4: O consumes 4 conditions per group, S 8, F 12. The first three arms compare **equal optimizer updates** and the last three `O144/S72/F48` compare **equal evaluator conditions (576)**, but the latter have different updates and GPU time. Do not call them equal total compute. These are cheap synthetic reward function calls, not real API costs.

Run seed **42 only first**. If it passes and run time is manageable, repeat all five arms with seeds **43 and 44** without changing any predefined parameters. Never select which seeds to show based on observed scores. If a run fails or time limit is hit, report partial results transparently and stop; do not silently adjust steps, seed or hyperparameters.

Evaluate **exact expected J** from complete binary-action enumeration at initialization and every 4 rollout groups (plus the final checkpoint), plus individual state q0/q1 and entropy. Graph J versus (a) evaluator conditions, (b) optimizer updates and (c) wall time. For costs, restrict common AUC to the actually observed common interval; use a predefined piecewise-linear interpolation and report its limits. Compare pairwise by seed; show uncertainty descriptively, with no significance claim from only three seeds.

Also log: per-step reward, distinct state, sampled joint actions, selected J and p, all counterfactual values, O-RLOO baseline, estimator coefficient distribution, loss, pre-/post-clip *global gradient norm* (not PPO ratio clip), effective wall time and CUDA memory. Keep raw logs/checkpoints and exact code/dependency hashes.

## 4. Fairness, ablations, and interpretation rules

- All new arms share model, seed schedule, initial policy, prompt, task distribution, action factorization, G=4, one optimizer step per **fresh** group and optimizer hyperparameters.
- Preserve the Bernoulli score estimator under the same on-policy sampling distribution. Full and sparse component-LOO use **the same parent state and reward realization**, and the deletion `None` remains distinct from valid action zero.
- Under an identical action bundle, the O/F/S weights differ; that is the tested intervention. Do not normalize one arm with group standard deviation while leaving others raw.
- Do not compare these results numerically to previous K=4/Clip/KL runs as if a single isolated factor had changed. They differ in sampling protocol and number of fresh groups.
- If Full-LOO improves both logit-gradient quality and cost-matched learning, that is a signal to investigate component credit further; it is **not yet evidence on actual Harness tasks**.
- If Full-LOO is not better than outcome-RLOO while its estimator is correct, treat this as a substantive negative result on this toy and report it. Do not redesign the reward after observing results.
- If Full-LOO beats Sparse-LOO at the same evaluator budget, attribute cautiously: Full uses more evaluations *per group* but Sparse sees more groups, so compare both equal updates and equal evaluator conditions.
- If none learn despite accurate gradients, perform a read-only diagnosis of optimization/scoring. Do not automatically increase model size or introduce a free-form patch generator.

## 5. Deliverables and authorization limits

Create under `round3_credit_assignment/`:

1. `GRADIENT_ORACLE_REPORT.md` with exact expectation, bias, covariance, variance and MSE, plus finite-difference and MC checks.
2. `LEARNING_COMPARISON.md` with all arms/seeds, initial/final J, paired deltas, budget-matched AUC, state-wise correctness, time and evaluator counts.
3. `METHOD_AND_LIMITATIONS.md`: formulas, baseline/action independence, shared gradient scale, why K=1 and how future ratio clipping would change the theory, remaining threats to validity.
4. Raw logs, adapters, machine-readable results, dependency snapshots, reproducible commands, and a single `AUDIT.json`. Avoid uploading model caches, adapter weights or secrets to a public repository.

**Final answer from Codex:** Explicit GO / MODIFY / STOP plus what mechanism was or was not supported. **Do not** use GLM/OpenAI API, initiate real Harness evaluation, tune a hyperparameter search, or proceed to a new phase without the researcher's approval.

### Related primary sources (background, not implementation authority)

- Ahmadian et al., ACL 2024, *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs* — https://aclanthology.org/2024.acl-long.662/
- Foerster et al., AAAI 2018, *Counterfactual Multi-Agent Policy Gradients* — https://ojs.aaai.org/index.php/AAAI/article/view/11794
