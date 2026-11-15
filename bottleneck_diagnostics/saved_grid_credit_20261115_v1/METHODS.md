# Exact estimator definitions and budget calculation

Let x=(d,r), d,r in {0,1,2}, independently uniform. The saved reward table is
R(d,r). Write s(x)=(onehot(d)-1/3, onehot(r)-1/3), a six-dimensional score.
The analytic gradient is g=E[R(x)s(x)] for six independent categorical logits at
the uniform policy. This coordinate choice is hypothetical, not a Qwen Jacobian.

* Outcome G=2: for IID x,y on the same task,
  H_O=(R(x)-R(y)) (s(x)-s(y))/2. Enumerate 81 equally likely ordered pairs.
* Full marginal: b_d(r)=sum_k R(k,r)/3, b_r(d)=sum_k R(d,k)/3.
  H_F=((R-b_d)s_d, (R-b_r)s_r). Enumerate nine equally likely x.
* Sparse marginal HT: draw J uniformly from {d,r}, then output twice block J
  of H_F and zero in the other block. Enumerate eighteen equally likely (x,J).

All expectations equal g because the baseline for a block is independent of
that block's action conditional on the other action. Full's baseline includes
the factual action in its exact marginal; this is valid, not a sampled group
baseline that improperly depends on the current action.

With disjoint score blocks, E[H_S|x]=H_F and
tr Cov(H_S)-tr Cov(H_F)=E||H_F||^2. The code verifies this with rational numbers,
stores full centered 6x6 covariance matrices and checks a separate softmax
objective by floating-point central differences.

Fresh-pipeline cost c is 2/5/3 for Outcome/Full/Sparse. Full uses the union of
the row and column (five configurations); Sparse uses one row or column (three).
No duplicate-draw discount, response cache, free counterfactual or draft reuse is
assumed. Each fresh pipeline is two Executor requests. This is a cost model, not
a measured execution optimization or a wall-time equivalence.

For each task t, let V_t=tr Cov(H_t), g_t=E H_t. Let Vbar=mean_t V_t and
B=mean_t ||g_t-gbar||^2 for gbar=mean_t g_t. The four tasks share the same six
policy logits in the hypothetical objective. At a total budget K=120 pipelines:

* Balanced: 30 pipelines per task, n_t=30/c independent draws per task,
  then average the four estimates. MSE=sum_t V_t/(16 n_t)=Vbar*c/120.
* IID tasks: draw the task independently and uniformly before each estimator;
  n=120/c draws. MSE=(Vbar+B)*c/120.

The 120 is chosen for integral counts across all three costs and four tasks;
it is not a newly authorized or executed model budget. It is not a fixed-seed
training endpoint, a neural-parameter MSE, or a proof of optimization speed.
All source collection costs remain disclosed separately. A different policy,
reward table, caching graph, score geometry or group size can change the ordering.

Reproduce in a new directory (never overwrite the original execution):

```sh
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 120s /usr/bin/python3 -B \
  bottleneck_diagnostics/saved_grid_credit_20261115_v1/exact_credit.py \
  --out /tmp/harness-rsi-saved-grid-credit-review-unique
```

Pure stdlib; no Torch, model, tokenizer, new verifier scoring, parameter update
or paid API is involved. CPU limit is 120 seconds / 128MiB peak RSS.
