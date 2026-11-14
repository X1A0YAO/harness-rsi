# Predictable state-conditioned query bound

This is a control-family diagnostic, not a novelty or neural-learning claim.
Fix a policy and a finite context S known before the current sampled action group.
For each s, choose one of the previously validated cheap estimates Y_s and its
corresponding residual R_s. Assume both have conditional mean mu_s, so Z_s=R_s-Y_s
has conditional mean zero. Choose lambda_s and q_s before this group's actions;
Q_s is an independent Bernoulli(q_s). For q_s>0 define

    G_s = Y_s + lambda_s Q_s Z_s/q_s.

For q_s=0 define G_s=Y_s and lambda_s=0. Then E[G_s|s]=mu_s. This does not require
matching Full conditional on each realized action group. It does require the
context not to conceal action-dependent selection or current-group calibration.

Let V_s=trCov(Y_s|s), K_s=trCov(Y_s,Z_s|s), L_s=E[||Z_s||²|s]>0. Expanding the
centered second moment, using E[Q_s]=q_s and its independence, gives

    trCov(G_s|s) = V_s + 2 lambda_s K_s + lambda_s² L_s/q_s.

An unconstrained fixed oracle lambda_s=-q_s K_s/L_s gives V_s-q_s D_s, where
D_s=K_s²/L_s <= V_s. All saved -K_s/L_s lie in [0,1], so the [0,1] coefficient
constraint is inactive for these saved records and all q_s in [0,1]. This is not
a general statement for constrained coefficients; the earlier interior-q
counterexample still applies outside this data family.

For context weights w_s, ex ante linear query costs c_s, fixed base cost C0 and
unchanged between-context trace T, the optimistic moment-cost objective is

    P(q) = (C0 + sum_s w_s c_s q_s)
           (T + sum_s w_s (V_s - q_s D_s)).

Holding the other coordinates fixed, its second derivative in q_s is
`-2 w_s² c_s D_s <= 0`. Thus for each coordinate at least one endpoint does no
worse. Replacing coordinates in turn reaches a vertex with objective no larger.
Consequently an optimum exists among all context query subsets. This does NOT
mean the only candidates are querying every context or no context. Family maps
can also be optimized by finite enumeration when fixed before the current group.

At an existing subset A with cost C_A and variance V_A, adding context s changes
the product by `w_s c_s V_A - w_s D_s(C_A+w_s c_s)`. It improves the product iff
`D_s > c_s V_A/(C_A+w_s c_s)`. This depends on A; the proof does not validate a
greedy selection algorithm or a learned scheduler.

## A strict-subset counterexample

Use four equally likely states, V_s=1, zero mu_s, C0=4, c_s=4. At00 let independent
zero-mean unit-variance Y,W give Z=-3Y+W, hence K=-3,L=10,D=9/10. Elsewhere take
Z=W, K=0,L=1,D=0. Fixed oracle coefficients are valid and within [0,1]. Products:

    no query:              4
    query only state00:    5*(1-9/40) = 31/8 = 3.875
    query every state:     8*(1-9/40) = 31/5 = 6.2

State gating can therefore matter, even when neither uniform endpoint purchases
queries. This is an analytic zero-mean estimation construction, not a measured
task, policy, reward, or empirical rescue of the seven saved neural snapshots.

## Scope of the numeric panels

We use w_s=1/4 and c_s=4. The conditional-state-average panel has T=0; the separate
IID-state-8D panel uses the previously saved between-state target trace. The
conditional average is a moment-cost panel, not a replay of changing-policy
round-robin SGD. Shared neural parameter geometry, clipping/AdamW, label fitting,
hard budget stopping, changing policies, action-dependent queries, nonlinear
cache/latency costs and novel contexts are outside the result. H only amortizes
the inherited 16-label state table; it is not a training horizon that was run.
