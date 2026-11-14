# Conditional variance, parameter gradients and residual credit

This note develops the fixed-policy algebra behind the current evidence and one
candidate next method. It does not report a new training experiment, demonstrate
novelty, or change historical pilot results. Baselines/control variates are established
tools, including [Wu et al.](https://arxiv.org/abs/1803.07246) and
[COMA](https://arxiv.org/abs/1705.08926). The deletion baseline here is not COMA's
policy-marginalized critic baseline.

## 1. What the Full/Sparse relation proves

Fix theta and a parent state s. Let B_1..B_G be independent bundles and let
`delta_ij=R(B_i)-R(B_i with component j deleted)`. Define the **parameter** score
`u_ij=grad_theta log pi_theta(e_ij|s,c_j)` and `h_ij=u_ij*delta_ij`.
With independent J_i uniform over the two components:

```
g_F = (1/G) sum_i (h_i0+h_i1)
g_S = (1/G) sum_i 2*h_i,J_i
E[g_S | B_1..B_G,s,theta] = g_F
Cov(g_S | s,theta) = Cov(g_F | s,theta)
                  + E_B Cov_J(g_S | B,s,theta)
```

Thus the covariance difference is positive semidefinite in **parameter space** as
well as logit space. More explicitly, for any deterministic fixed-policy score
Jacobian L_s mapping the two relative-logit coordinates to shared parameters,
`g_theta=L_s*g_z`, and `Cov_theta(S)-Cov_theta(F)=L_s*(Cov_z(S)-Cov_z(F))*L_s^T`.
For random states, condition on s first; equal conditional means imply the same
ordering after adding the common state-selection covariance. The same proof uses
an8-coordinate policy table and its state-to-parameter Jacobian.

This is a consequence of conditional expectation, not a new general statistical
principle. No measured LoRA Jacobian is needed for the **qualitative ordering** under
these assumptions. A measured Jacobian is needed to report its numerical magnitude,
effective directions, or compare Full to Outcome from a mere logit trace ordering.
Previous reports' caveat about unmeasured parameter variance is retained for those
quantitative claims and for the Full/Outcome comparison; it should not be read as
denying this fixed-policy Full/Sparse theorem.

Assumptions: factorized policy with fixed scores, independent deletion draws,
counterfactual returns corresponding to the same parent bundle, exact/deterministic
toy reward (or an explicitly coupled common reward realization), unchanged theta
within the estimate, and comparison before nonlinear optimizer transformations.
Different learned policies in different arms are not the same fixed-policy sample.
Naive component deletion in an autoregressive edit policy also needs a separate
baseline-independence proof; the toy factorization does not establish it.

## 2. Why this does not settle learning or evaluation efficiency

Global norm clipping `g -> g*min(1,c/||g||)` is nonlinear. In general,
`E[clip(g_S)|B] != clip(E[g_S|B])`; the conditional-expectation proof does not pass
through this map. AdamW additionally depends on moving moments and parameter decay.
Even linear fixed preconditioning would establish only a fixed-estimate covariance
ordering, not a finite-horizon learning theorem. There is no contradiction between
Full's raw gradient ordering and its worse observed budget-matched trajectory.

Moreover, Full pays12training conditions/group, Sparse8and Outcome4. A fixed
evaluation budget produces different numbers of states/groups/optimizer steps.
The first-stage variance-times-cost metric assumes repeated fixed-policy estimates;
it does not model optimizer state evolution, shared representations or nonstationary
samples. [Tucker et al.](https://proceedings.mlr.press/v80/tucker18a.html) is a relevant
warning against inferring learning benefits from the baseline story alone; their
benchmark findings are not claimed to prove this particular toy's cause.

## 3. Candidate: residual credit, CPU gate completed; learned method untested

Let `tilde_delta_ij` be a frozen, detached prediction for each component, available
**before** choosing J_i. It may depend on the state, sampled parent actions and
already measured full return. It may not be fitted on the current selected deletion
and then retrospectively treated as independent of that same selection. Train a
surrogate on earlier ledger data or use an explicitly valid independent fold.
Keep positive selection probabilities p_ij, initially fixed at1/2:

```
hat_delta_ij = tilde_delta_ij
            + 1{J_i=j}/p_ij * (delta_ij-tilde_delta_ij)
g_R = (1/G) sum_i sum_j u_ij * hat_delta_ij
```

Only the selected delta is evaluated. All components receive the cheap surrogate
term; the selected component receives an importance-weighted residual correction.
Condition on B, all pre-selection predictions, and all fixed scores. Then
`E_J[hat_delta_ij]=delta_ij`, so `E_J[g_R|B]=g_F`. If the surrogate is zero, this is
Sparse. If it is exact, deletion randomness contributes no variance and the
estimate equals Full. Neither boundary is evidence that a learnable surrogate
will be accurate at low cost.

For `r_ij=u_ij*(delta_ij-tilde_delta_ij)`, independent selections across bundles give

```
trace Cov_J(g_R|B) = (1/G^2) sum_i [sum_j ||r_ij||^2/p_ij
                                           - ||sum_j r_ij||^2].
```

The variance is governed by residuals, not by unbiasedness alone. A poor surrogate
can increase it. Oracle residual norms would give `p_j proportional ||r_j||` in the
unconstrained single-index allocation, but are not observable cheaply; this is not
an implementable allocation rule without another estimator. Initial tests should
keep p=1/2and avoid confounding adaptive sampling with credit prediction.

This is a model-assisted Horvitz-Thompson/control-variate construction, **not a
novelty claim**. Its prospective research contribution would require a harness-specific
surrogate, valid coupling/selection ledger, realistic costs and matched-budget
learning evidence beyond established control-variate work. No such evidence exists yet.

## 4. Falsifiable next checks

The [review protocol](NEXT_STAGE_REVIEW.md) first asks whether the estimator remains
unbiased under the actual intended information flow, whether residual error reduces
conditional variance after accounting for data acquisition, and whether any benefit
survives norm clipping/optimizer dynamics. Oracle predictions may verify identities
but cannot be used as free information in a deployable method comparison. No training
or additional real reward queries have been run for this proposal. The finite CPU
identity/cost/logit-clipping gate is now completed; see section 6 below. This does not
make a learned surrogate or actual model-gradient path validated.

## 5. Sequence actions and deterministic fallback

Autoregression inside one component does not itself invalidate a whole-component
baseline. Given fixed shared context, independent component sequences can use
u_j=grad log pi(raw_j)=sum_t grad log pi(token_jt|prefix), including learned EOS
choices. The baseline must remain independent of that whole sampled sequence.
Cross-component autoregressive dependence is a separate issue, illustrated by the
preserved credit_validity_boundary_v1 counterexample.

A new [exact sequence diagnostic](../overnight_exploration_20261113/sequence_credit_cpu_v1/REPORT.md)
checks 27 finite policies with variable lengths, many-to-one effective actions,
per-component fallback and shared parameters. Raw sum scores make Outcome, Full
and Sparse unbiased for the unconditioned fallback objective. Token-average scores,
omitted learned EOS scores, or replacing raw score by a canonical representative
score do not. Sparse conditional expectation and its covariance decomposition
still hold toward the corresponding *biased* Full estimator. Thus those identities
do not establish that the Full target is the policy gradient.

The exact score of the induced effective distribution is instead the conditional
expectation of raw score given the effective action; this gives a Rao-Blackwell
identity in the finite example. Computing a canonical sequence's likelihood is not
the required sum over all raw preimages. The induced-score result is an oracle
identity, not a free language-model marginalization method or novelty claim.
See the [proposed score contract](../overnight_exploration_20261113/sequence_credit_cpu_v1/SCORE_CONTRACT.md).
No Qwen score/gradient implementation, PPO/KL, surrogate or learning result is added.

## 6. The cheap estimator is a necessary control

The [residual information/cost gate](../overnight_exploration_20261113/residual_credit_cpu_v1/REPORT.md)
reuses seven fixed policies and checks all G4 action/deletion configurations for
13 estimators. Residual-zero equals Sparse; the perfect oracle equals Full; oracle
error scaling and conditional covariance identities pass. All oracle controls pay
Full information cost. A frozen initial-state deletion-return table pays 16 setup
labels per hypothetical arm, including its cheap no-deletion control.

At these points, factual-return residual prediction reduces Sparse variance but
has a higher nominal variance-times-cost product than the same factual score
estimator with no deletion query. RLOO-based prediction instead increases Sparse
variance. State-table residuals have some favorable setup-dominated product cases,
but they do not become the best scheme in the disclosed derived common-budget
panels. These are fixed logit moments, not learned predictor or training results.
The result requires keeping cheap controls, not promoting every successful
conditional-mean check to a cost-efficient method. It also does not imply that
RLOO is universally inferior, or explain the old clipped/AdamW learning trajectory.

## 7. A control coefficient is a bound, not a learned method

For a cheap unbiased estimate Y and its residual R, let Z=R-Y with E[Z]=0.
An independent group query Q of fixed probability q gives Y+lambda*Q*Z/q.
For a coefficient fixed before current data, the mean stays correct even when
the conditional Full-matching identity is intentionally relaxed. With V0=trCovY,
K=trCov(Y,Z), L=E||Z||², its trace is V0+2lambda K+lambda²L/q. The unconstrained
oracle coefficient is -qK/L. Under linear cost C0+C1q, the optimized moment-cost
product is concave in constant q and has an endpoint minimum. This limited result
does not extend automatically to coefficient bounds, adaptive query selection,
variable costs, nonlinear optimization or hard-budget stopping.

The [saved-array oracle check](../overnight_exploration_20261113/deletion_control_cpu_v1/REPORT.md)
validates these formulas and gives a bounded-coefficient interior counterexample.
At H64, free oracle coefficients leave factual/state queries unattractive versus
their own cheap controls. RLOO has a small conditional-cost improvement, yet its
oracle result still loses to the fixed factual no-query control. No coefficient
was trained, and its population calibration/inference cost is excluded. Classic
control-variate adaptation is prior art; this is a diagnostic bound for the
current family, not a novel or deployable Harness-learning result.

## 8. Predictable context queries do not remove the cheap-control requirement

If the context s is known before current actions and E[Z_s|s]=0, fixed lambda_s
and an independent query coin preserve the conditional target. The optimized
trace is V_s-q_s D_s, D_s=K_s²/L_s. Under linear ex ante cost,
P(q)=(C0+sum w_s c_s q_s)*(T+sum w_s(V_s-q_s D_s)) has coordinate second
derivative -2w_s²c_sD_s<=0, so an optimum exists at a context query subset.
This extends the fixed-q scalar bound under these precise assumptions; it does
not cover action-dependent context/calibration or constrained coefficients in
general. The saved coefficients happen to keep the [0,1] constraint inactive.

The [state-query extension](state_query_bound_20261114/REPORT.md) retains all
16 query subsets and 81 maps of the existing cheap families. All70 specified
policy/horizon/state-noise panels choose no new queries against the equally
flexible cheap oracle. A rational example nevertheless has a strict-subset gain,
so the data result is not a universal impossibility theorem. State-table usage
always pays the inherited full16 setup/H, coefficient/family calibration stays
free, and no learned scheduler or real parameter-gradient covariance is measured.
