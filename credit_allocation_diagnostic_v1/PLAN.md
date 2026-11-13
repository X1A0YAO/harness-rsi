# Frozen CPU allocation diagnostic — 2026-11-13

Question: how much of Sparse-LOO's logit-gradient noise can changing component
selection probabilities remove, without changing the deletion estimator?

Scope fixed before execution: reuse all seven archived policy tables, four states,
four binary-action pairs, G=4. Compare Outcome-RLOO, Full-LOO, uniform Sparse,
state-fixed optimal Sparse, and parent-action-conditional oracle Sparse. No policy
selection, new seeds, Monte Carlo, reward change, model load, GPU, training, API,
dependency install, or real Harness execution. All old artifacts remain untouched.

Budget: one CPU analysis invocation, 180-second external timeout, at most 7,168
four-parent groups for independent Outcome validation, 112 single-parent action
points for credit moments, plus finite algebra checks. Toy reward-function calls
used to verify deletion semantics are counted separately; these are deterministic
CPU calculations, not new Executor evaluations. Plotting is a separate CPU-only
render of the saved results, at most 60 seconds. Stop on any failed invariant;
preserve output/failure instead of overwriting or selecting alternative inputs.

Checks: archived input/cache SHA256, original reward/delete semantics, exact
normalization and unbiasedness, analytic gradient, independent central difference,
archived Full/Sparse/Outcome covariances, total covariance decomposition, positive
semidefinite selection covariance, Cauchy-Schwarz optimum, and numerical grid
cross-check. Include uniform random-state eight-dimensional policy-table variance.

The optimum is for Euclidean relative-logit coordinates, not measured LoRA
parameter gradients or clipped AdamW updates. Component draws are independent
across parents; this is not a bound on correlated/stratified selection, control
variates, other baselines, or every one-query estimator. Oracle rules know deletion
effects/moments unavailable for free in a black-box task. Their nominal Sparse
cost product is an optimistic bound, not a deployable method's measured efficiency.

Outputs: source and input hashes, exact per-state/aggregate moments and probabilities,
validation record, CPU log, scientific figure, report. The experiment is bounded
local mathematical diagnosis under the recorded small-scale authorization; it
does not authorize restoring interrupted training or expanding experimental scale.
