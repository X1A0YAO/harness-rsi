# Exact finite budget-boundary diagnostic, CPU only

Purpose: separate action-dependent censoring of a credit sample from averaging
over a random number of completed groups. Test finite abstract examples, not
real model runtime or an explanation of the stopped toy numerical failure.

One stdlib/Fraction enumeration, no simulation or data/model calls. Policies
Bernoulli p=1/10,...,9/10; R(a)=a, logit score=a-p, target mu=p(1-p).
Group evaluation costs c(a)=1+a; abstract proposal costs are not modeled. This
does not claim free Proposer tokens in any actual Harness budget.

For B=1,...,8 compare: POST_DRAW_ACCEPT_IF_FITS (discard unaffordable draw then
stop), PREDICTABLE_MAX_RESERVE (only draw when remaining>=2), FIXED_N=floor(B/2).
Enumerate every path with exact rational probabilities. Report P(N=0), E(N),
E(sum h), E(mean h |N>0), ratio of expectations when defined and
E(sum h)-mu E(N). Explicitly label random-denominator bias and missing outcomes.
Add one two-component unequal-cost HT boundary example with known contributions
(1,1), uniform component sampling, costs(1,2). No proposed new algorithm or
novelty/real training conclusion.

Predefined controls: total probability1 and cost<=B for all216cases; predictable
reservation martingale identity exact for all72cases; fixed-N mean exact for
63nonemptycases; B1 postdraw observed mean0 and zero-completion probabilityp;
B3,p1/2 reserve mean5/16 vs target1/4 despite the aggregate identity; correct
single-group HT bias example. Failure stops this one enumeration, no retry.

Budget: CPU30seconds plus5cleanup, AS512MiB, <=100000enumerated terminal paths,
new artifacts<=8MiB; no network/importTorch/tokenizer/weights/GPU/paid APIs,
backward/updates0. Source frozen before one run; failures/partial records retained.
Afterward stdlib saved-result audit/reporting allowed without rerunning enumeration.
This follows overnight offline-only scope and does not reset previous failures.
