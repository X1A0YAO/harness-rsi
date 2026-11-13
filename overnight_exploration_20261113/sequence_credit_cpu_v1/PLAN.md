# Sequence-score and fallback identity gate, CPU exact arithmetic only

Purpose: test which score corresponds to the unconditioned fallback policy in a
variable-length component action. Extend the earlier binary/dependent-edit checks,
without repeating them or changing any existing reward/training code.

An artificial 3-token decision tree has5raw terminated paths per slot. First choice
EOS/A/B; A/B then choose EOS or C, with a final deterministic EOS after C. Empty EOS
and B-C-EOS are invalid and independently fall back to parent P. A-EOS and A-C-EOS
map to the same effective G, B-EOS maps to effective B. Two independently sampled
slots share the same5logit parameters. Frozen utility table over(P,G,B):
[[1/5,3/5,1/10],[3/5,1,1/4],[1/10,1/4,0]]. These are artificial table values, not
task scores or a new reward in any old experiment.

Policy grid: first-token probabilities(1/5,1/2,3/10),(1/10,3/5,3/10),(2/5,1/5,2/5),
q_A and q_B each1/5,1/2,4/5:27points,25raw pairs each,2Sparse selections. Exact
Fraction arithmetic; no MC, optimization, seed, tokenizer, LM or evaluator call.

Compare10raw estimators: outcome score sum; Full raw sum; Sparse raw HT; Full
token-average; Sparse token-average HT; Full omitting learned EOS score; Full
canonical-replay score; Full masking only invalid component with fixed denominator;
Full dropping invalid bundles and normalizing accepted mass; Full exact induced-
effective-policy score (oracle identity only, not an implementable free LM marginal).
All methods target the same unconditioned fallback J unless explicitly labeled
biased/changed target. Report means, full5x5covariances, bias and accepted mass.

Predefined checks: exact probability normalization; zero raw-score mean; analytic
gradient of m^T R m with m=(p_E+p_B(1-q_B),p_A,p_B*q_B), shared parameters; Outcome,
Full, Sparse, invalid-component fixed-denominator mask and induced-score means
equal that gradient. Pointwise Sparse mean=Full for raw AND token-average versions;
Cov(S)-Cov(F)=E[(h0-h1)(h0-h1)^T] for each. Induced-score Rao-Blackwell covariance
identity exact. q_A true gradient0, token-average/canonical q_A bias positive,
omit-EOS q_A bias negative. Do not require invalid-bundle bias in everycase; report
all cancellations. No posthoc threshold/parameter changes or retries on failure.

Budget:one stdlib process30seconds+5cleanup, AS512MiB, <=20000weighted estimator
outcomes,8MiB artifacts. No network/heavy libraries/weight reads/GPU/backward/
parameter updates/paid APIs. Save every artificial pair/estimator atom in journal;
freeze sources before execution. Saved-file moments/closed-form audit and lossless
archival afterward do not rerun the policy experiment. Old failures remain stopped.
No actual Qwen scoring, KL/PPO numerical implementation or learning/transfer claim.
