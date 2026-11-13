# Fixed-coefficient deletion control: read-only oracle value bound

Use only saved residual_credit_cpu_v1 distributions/JSON, seven policy points,
four states, and three pairs:Outcome_factual/R_factual, O/R_rloo,
Outcome_state/R_state. No policy/reward/selection enumeration is repeated, no new
labels/Executor/model/tokenizer/ML fitting/GPU/backward/updates/paid API.

For each saved pair let Y be the cheap G4estimate and Z=R-Y the selected deletion
correction. Both estimates target mu, so E[Z]=0. For fixed scalar lambda and independent
group query Q~Bernoulli(q), define G=Y+lambda*Q*Z/q for q>0; q0 means Y,lambda0.
Compute V0=trace Cov(Y), K=trace Cov(Y,Z), L=E||Z||². Check
V(q,lambda)=V0+2lambda*K+lambda²*L/q and oracle lambda*(q)=-q*K/L.
Coefficients/query rates are fixed before current actions, independent of current
data/J/Q. This changes the conditional Full-matching target while preserving the
population policy gradient. No claimed data-adaptive implementation.

Predeclared q grid0,1/8,1/4,1/2,1. Report lambda0,lambda1, unconstrained oracle and
oracle clipped to[0,1]. Directly verify saved-array mixture moments at q=.5,1 and
lambda0,1,oracle:84state-policy-family records*6mixtures*4352weighted branches =
2193408branch-vectors. All other moments derived from saved covariance identities.
Numerical tolerances1e-12, float64; no MC or exact-rational claim. Failure stops,
no retry; save partial logs. Source/data hashes frozen before one CPU run.

For each policy aggregate conditional variance and hypothetical IID-state8D variance.
Compare one common lambda to state-specific oracle lambdas; state-table setup16
amortized over original H=1,4,16,64,256. Nominal expected group costC0+4q whereC0
is4(or4+16/H). Calibration of K/L and actual model/token/GPU/predictor cost excluded:
these are explicitly optimistic ORACLE BOUNDS, not deployable wins. Report maximum
allowable extra cost before any apparent advantage disappears. If acquiring the
full toy reward table is considered, exact oracle gradients also become available;
do not call that fair evidence for a learned coefficient.

Check algebraic Cauchy boundK²<=V0L and the unconstrained-oracle product's concavity:
P(q)=(C0+4q)(V0-q*K²/L), so no interior q improves on both endpoints under these
specific assumptions. Do not extend this to action-dependent q, clipped coefficients,
state-adaptive allocation, varying latency/caches, nonlinear optimization or finite
hard-budget stopping. Products are fixed-policy asymptotic moment-cost quantities.
Include one analytic non-policy counterfixtureV0=1,K=-2/5,L=4/25,C0=C1=1:
when lambda is restricted to[0,1], q=sqrt(4/5),lambda1 beats both q0andq1. This
checks the theorem's limitation, not a new model/policy/evaluator experiment.

One NumPy CPU process60seconds+5cleanup, AS2GiB/RSS256MiB,2193408branch-vector cap,
8MiB artifacts. Network/ML/weights denied during calculation; no source downloads.
Subsequent saved-result audit/rendering/reporting only. Any figure evaluates stored
quadratics and is not a new query/grid experiment. Current night GPU authority0,
old failures and original source/weights/logs remain unchanged.
