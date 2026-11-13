# CPU-only credit variance under one saved gradient geometry

Purpose: determine whether the nominal variance-times-evaluation-cost ordering in
relative-logit coordinates survives a fixed shared linear map at seed42 theta16.
This is a proxy calculation from saved vectors, not a new measurement of the
finite-precision neural backward, clipping, AdamW, learning or transfer.

Fixed scope before execution:

- One endpoint, four states, G=4 independent parent bundles; unchanged toy reward,
  None-deletion semantics and independent component policy.
- Outcome-RLOO (O), Full-LOO (F), uniform Sparse-LOO (S), plus a deliberately
  optimistic parent-oracle Sparse design (P) with rho_j proportional to the norm
  of its saved-vector contribution. The oracle's information is not free in a
  real experiment; its nominal cost product is a lower-bound diagnostic.
- Exactly256 parent groups per state. Enumerate16 independent component choices
  per parent group for S and P. Total34,816 weighted group estimates, no Monte Carlo.
- Recompute48 static toy reward values (4 factual +8 deletion values per state),
  compare with48 calls to the unchanged reward implementation:96 CPU toy calls.
  These are not new Executor measurements or acquired labels for a trained method.
- Read the published8x8 Gram and saved forward probabilities; verify input hashes
  and all24 recorded forwards agree, and trace(Cov) identities independently.
- Report conditional, balanced-four-state and IID-state designs separately; the
  historical learner used balanced cycling. Cost per group O/F/S/P=4/12/8/8.
- Identity and diagonal-Gram metrics are descriptive coordinate/geometry contrasts,
  not alternative learned policies. No model-capacity or causal claim from them.
- 180seconds wall-clock plus10seconds termination grace; one execution, no retries,
  explicit working arrays under64MiB. Stop on input mismatch, nonfinite values,
  inconsistent probability mass/means, covariance or conditional-expectation checks.
- 0 model loads, forwards, backwards, parameter edits/updates, GPU calls, paid APIs
  and real Harness evaluations. Do not restart the stopped long experiment or alter
  its5% numerical gate. Preserve all older files and refuse output overwrites.

Input anchors:

- response_robustness_cpu_v1/RESULTS.json SHA256
  `1b7ab57f1eb294b3d40c38f53151cfc2cfe84a45a895832e59a92f9d08eb0eb2`
- backward_scaling_probe_v1/execution/events.jsonl SHA256
  `fb9465b6eb2778bffce9e18cd5dc29d581b8564c4a8619e13ec861de520970b7`
- unchanged harness_rsi_4060_smoke.py SHA256
  `0af043c0fb9c0bc0b4380b96702f502b68bd59bd41f819cb692da03d31f28f98`

Critical limit: the saved unscaled margin rows do not form a validated arbitrary-
weight numerical Jacobian. A roughly6.04% mismatch was measured for one exact-J
weight vector, which does NOT bound errors for arbitrary sampled weights. This
analysis therefore cannot promote a proxy covariance into an actual QLoRA gradient
covariance or repair the failed measurement gate. No universal numerical error
bound is assumed.
