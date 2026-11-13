# Qualification of reconstructed-gradient claims

This note updates interpretation, preserving the original endpoint reports, arrays and hashes. It does not change the stopped experiment's 5% criterion or authorize a model run.

At Exact-J48 we measured eight unweighted margin gradients `a_i` by separate backwards, constructed `K_ik=a_i^T a_k`, and evaluated `d_reconstructed=sum_i w_i*a_i`. The reported responses are exactly projections onto **that reconstructed vector**. Negative cross terms and sign changes under different offline weights are properties of those recorded vectors.

However, the Exact-J48 protocol did not also measure the real joint loss backward `d_joint` at that same endpoint. Exact calculus identifies `d_joint=d_reconstructed`; the finite-precision implementation needs a numerical check before that identity is used to describe the actual training direction. A later run at different parameters (t=0 and t=16) measured roughly 4.56% and 6.04% mismatch, with strong cancellation. These observations do not measure the error at Exact-J48 and do not prove its response signs are wrong. They do demonstrate that equality cannot be assumed merely from the analytic chain rule.

Consequently:

- Supported: the eight measured margin-gradient vectors exhibit opposing directions; their prescribed J-weighted reconstruction predicts negative responses for two XOR pairs.
- Conditional: those projections describe the true joint-backward direction only to the extent that the same-endpoint reconstruction error is sufficiently small relative to each response. High global cosine alone does not settle small individual responses.
- Unverified: the actual AdamW step, its history contribution, and the historical cause of all three regressing pairs. None follows from the reconstructed Gram alone.

For a measured reconstruction error `e=d_joint-d_reconstructed`, the response error is bounded by `|a_i^T e| <= ||a_i||*||e||`. A negative reconstructed response smaller than this bound is not a robust sign claim about `d_joint`. The failed t=16 gate prevents continuing the planned optimizer-history analysis under the original protocol.

The Full-versus-Sparse covariance identity remains a mathematical statement about the exact estimator under a fixed shared linear Jacobian. A finite-precision mismatch in one instrumentation method neither disproves it nor establishes an implemented variance improvement. Likewise, numerical mismatch is not Monte Carlo sampling variance and must not be inserted into an estimator-variance comparison as if it were random independent noise.

The proposed fixed-t=16 backward-scaling path check is a measurement-validation experiment, not a new credit algorithm. If weighting before backward improves agreement, its gradients remain specific to those fixed weights; they cannot automatically be reused as an arbitrary-weight Jacobian or an AdamW counterfactual.

A separate fixed tiny CPU graph validates the proposed measurement logic: float64 path differences are below4.83e-17 absolute; in its BF16 case, scaling before backward matches the joint gradient while scaling after backward differs by relative L2 0.00187640. This is an implementation example, not evidence of the source or size of the Qwen discrepancy. The [CPU fixture report](../bottleneck_diagnostics/backward_scaling_cpu_v1/REPORT.md) preserves the failed import launcher and successful module entry point. No Qwen inference or training accompanied this check.

The subsequently and separately approved [Qwen t=16 path measurement](../bottleneck_diagnostics/backward_scaling_probe_v1/REPORT.md) completed with24forwards,17backwards and0updates. Its before-backward weighted path has relative mismatch0.039697to the joint path, compared with0.060383for after-backward weighting. The ratio0.657422does not meet the prespecified at-most-half criterion. This narrows neither the whole discrepancy to one cause nor the numerical claim at the different Exact-J48 endpoint. The fixed tiny graph's exact before-weighting agreement does not transfer to this measured Qwen point. These are measurement results, not authorization to modify the long-run gate or restart training.

Sources: [endpoint protocol and results](../bottleneck_diagnostics/endpoint_geometry_v1/REPORT.md), [stopped joint-gradient check](../bottleneck_diagnostics/optimizer_history_execution_v2/REPORT.md), [saved-array decomposition](../bottleneck_diagnostics/gradient_mismatch_cpu_v1/REPORT.md), [proposed path check](../bottleneck_diagnostics/gradient_mismatch_cpu_v1/PATH_REVIEW.md).

## Fixed-vector sign qualification at the subsequently measured t=16 point

A [CPU-only saved-vector analysis](../bottleneck_diagnostics/response_robustness_cpu_v1/REPORT.md) now directly compares each unscaled margin vector with the recorded joint-gradient ascent vector. All eight Cauchy intervals exclude zero and agree with direct dot products; the two XOR entries remain negative. This establishes fixed-vector sign robustness to the measured reconstruction error at t=16, not at the different Exact-J48 endpoint. It does not cover numerical error in the individual margin vectors, validate a finite parameter move, identify AdamW history, or override the original long-run gate.

The raw and unit-row Gram matrices concentrate approximately96.18%and96.10%of trace in their first two eigen-directions. Positive eigenvalues remain in all eight directions. Orthogonal state contrasts show a dominant common-output gradient for each component, while the XOR/y contrasts are nonzero and weaker. These are local recorded-vector properties, not a low-rank-capacity impossibility theorem or a variance-cost result for the credit estimators.
