# Three backward paths: fixed tiny CPU fixture

**CPU validation passed. No Qwen load, CUDA initialization, optimizer creation or training update.**

The fixture uses one fixed two-layer tanh graph, eight inputs, seed42, and the same four-state exact-J objective/labels. Trainable tensors remain unchanged throughout. Three fixed precision cases were evaluated once each; no tuning/search for a preferred ordering occurred.

A computes one joint loss backward. B propagates the same detached float upstream weights inside each separate backward, then sums recorded parameter gradients. C backpropagates unweighted margins and applies the same weights afterward on CPU. The float64 identity gate requires absolute error≤1e-10; lower-precision cases are measurements, not forced pass/fail claims about Qwen.

| CPU arithmetic | B vs A relative L2 | C vs A relative L2 |
| --- | ---: | ---: |
| float64 | 1.94179e-16 | 2.00420e-16 |
| float32 | 7.70458e-8 | 8.03503e-8 |
| bfloat16 | 0 | 0.00187640 |

The maximum float64 absolute discrepancy is 4.82e-17. In this particular BF16 graph B matches A exactly while C differs by approximately0.188%. This is a concrete numerical example of pre-backward scaling versus post-backward scaling changing a computed gradient. It is not a measurement of the Qwen/NF4/SDPA pathway, does not explain its6.04%mismatch, and does not authorize lowering the original5%threshold. No stochastic estimator variance, optimizer-history effect or learning advantage was measured.

The first launcher failed at repository-package import before any fixture forward. Its exit1 and log are preserved; a module entry point corrected the software invocation without changing arithmetic or tolerance. See [entry-point note](ENTRYPOINT_NOTE.md). The actual evaluation ran 72 tiny forward calls,51 tiny backwards and3 logit-only derivatives, with zero parameter updates and `cuda_initialized:false`; module.exit_code is0. This corrected software launch is not a retry of the stopped Qwen experiment.

Outputs: [complete measurements](RESULTS.json), [successful full log](module.log), [fixed CPU scope](PLAN.json), [source](check_paths.py). The actual single-checkpoint Qwen path diagnosis remains [proposed and unexecuted](../gradient_mismatch_cpu_v1/PATH_REVIEW.md).
