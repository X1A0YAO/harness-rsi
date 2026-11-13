# Saved-array audit and descriptive budget derivation

Main enumeration already completed once with its frozen PLAN. This step reads its
NPZ/JSON only, recomputes moments with a distinct second-moment formula and scalar
checks, and archives complete saved output. No policy/estimator selection configs,
reward/model calls, fitting, RNG, updates or new training. Do not modify main source.

Audit all364raw and1092clipped moment tables; NPZ allow_pickle=False. Check source,
archive covariance and residual identities within1e-12; no retry of the experiment
on audit disagreement. CPU audit bound60seconds, AS2GiB/RSS512MiB, no ML/network;
artifacts including original distributions32MiB and night aggregate2GiB.

Summarize all7frozen policies and all13methods. Planned T=1,4,16,64,256 amortization
products remain clearly different from equal-total-budget variances. As a separate
DESCRIPTIVE POST-ENUMERATION arithmetic panel derive B=4*T from those existing T,
the cheapest four-condition group. Let n_m=floor((B-setup_m)/cost_m), report undefined
if n_m<1; else covariance trace of the mean is V_m/n_m. Report both conditional
balanced-style trace panel and hypothetical IID-state8D panel; retain unused budget.
The conditional column fixes one state for n groups then averages four state
variances; it is not a completed balanced four-state8D estimate when n is not a
multiple of4. This clarifies the earlier 'balanced-style' wording without changing
the saved numbers. This adds no action/model data and is not a preregistered performance test, learning
curve, significance result or estimated actual GPU cost. Setup is paid once per arm.

Report favorable/unfavorable residual cases against Sparse AND the corresponding
cheap no-CF baseline. Oracle-alpha controls pay full12conditions, not8. No learned
surrogate was fitted. Copy references/current source digests, archive all arrays
and original JSON, verify every member after compression. Summary files may be
uploaded together with the same-byte archive; keep raw local originals unchanged.
