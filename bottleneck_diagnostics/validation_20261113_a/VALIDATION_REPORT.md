# Bottleneck implementation validation

**CPU PASS; GPU NOT RUN. Approval still pending.**

10 logit tables, 320 central finite-difference coordinates.
Max FD error=2.839e-11; max enumeration/gradient error=9.714e-17.

No Qwen loading, CUDA initialization or experimental optimizer updates. Cached policy probabilities are inputs, not new model inference.

- canonical labels and original None deletion semantics
- both objectives:10 CPU logit tables, analytic/FD gradients, sign, shift invariance, exact reward enumeration
- shared CPU parameter Jacobian chain rule and loss averaging /8 versus /4
- success requires all8 correct probabilities; common output bias has zero discrimination
- fixed seed/98updates, approval denial, mismatched scope rejection, no overwrite
- unapproved CLI rejects before importing Torch or GPU runtime in a fresh process

The eight-forward combined GPU graph, VRAM feasibility, saved adapters and real optimizer behavior have not been validated. The proposed one-update gates are required only after human approval. CPU PASS is not a GPU gate or a successful positive-control result.
