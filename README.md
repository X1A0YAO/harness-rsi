# Harness-RSI

This project is located at `D:\Proj\harness-rsi`
(`/mnt/d/Proj/harness-rsi` in WSL2). Its sibling `weight-space-rsi` is a separate project.

The goal is a reproducible ACL research paper on reinforcement learning for harness
improvement. Current evidence is a **synthetic pilot**, not a completed paper or a
validated real-Harness method. The recommendation remains **MODIFY**.

The current [research route v2](RESEARCH_ROUTE.md) asks **when component attribution
is worth its cost, and whether the Proposer learns transferable harness improvement**.
It does not presume S-CLOO must win. The next proposed step is a reviewed
[same-model/interface bottleneck diagnosis](paper/BOTTLENECK_DIAGNOSTICS_PREREG.md),
not an automatically launched method experiment. No new training is approved.

The diagnostic now has a [reviewable implementation and CPU validation](bottleneck_diagnostics/IMPLEMENTATION_REVIEW.md).
Its frozen contract remains pending human approval: seed42only, at most98updates
including two gates, with a30-minute timeout. No Qwen/GPU run has been performed
for this implementation; CPU gradient/admission checks are not positive-control results.

Round 3 verified exact credit-estimator gradients at seven frozen policy points.
All three estimators are unbiased; Full-LOO has lower logit-space variance than
Sparse-LOO. Only seed 42 completed all five training arms. At 576 training evaluator
conditions, final J was Outcome-RLOO=0.154365, Sparse-LOO=0.112279 and Full-LOO=0.091516.
Seed43 stopped after46/48 steps of its first arm during interruption; seed44 did
not start. Partial logs are preserved, without claiming a multi-seed result.

- [Current evidence and claim audit](paper/EVIDENCE_LEDGER.md)
- [Working manuscript, explicitly incomplete](paper/MANUSCRIPT.md)
- [Variance proof and proposed residual-credit estimator](paper/CREDIT_VARIANCE_AND_RESIDUAL.md)
- [Next-stage review protocol, not executed](paper/NEXT_STAGE_REVIEW.md)
- [Round-3 oracle report](round3_credit_assignment/GRADIENT_ORACLE_REPORT.md)
- [Round-3 learning comparison](round3_credit_assignment/LEARNING_COMPARISON.md)
- [Round-3 conclusion and interruption disclosure](round3_credit_assignment/RESEARCH_CONCLUSION.md)

No additional training, paid API call or real Harness execution is authorized by
this README. Large experiments require the human researcher's approval. Model
caches, adapters and credentials are never included in the publication snapshot.

- [Stability pilot report](round2_ppo_kl_pilot/COMPARISON.md)
- [Reviewed findings](round2_ppo_kl_pilot/REVIEWED_FINDINGS.md)
- [Artifact index](round2_ppo_kl_pilot/ARTIFACTS.md)
- [Pilot method](round2_ppo_kl_pilot/METHOD.md)
- [Round-1 results](round1_results/REPORT.md)
- [Round-1 read-only diagnosis](round1_results/DIAGNOSTIC_REPORT.md)
- [Directory relocation and historical path mapping](DIRECTORY_LAYOUT.md)

All raw logs, saved adapters, reference probabilities, mathematical checks and
reported failures are preserved. The current results concern synthetic policy
optimization, not real Harness edits or out-of-distribution generalization.
Model-capacity limits have not been established by an upper-bound control.

### Figures

![Exact gradient quality](round3_credit_assignment/gradient_quality.png)

![Equal training-evaluator budget, seed42 only](round3_credit_assignment/equal_budget.png)

Older literature/design documents are historical hypotheses. Their novelty and
success claims must not be treated as established by the pilots or as an up-to-date
comprehensive literature review. See the claim audit before reusing them in a paper.

Initial literature/design documents remain in this directory. Phase-0 simulations
are under `sim/` and `sim_results/`; conflicting older root files were preserved
under `legacy_root/` rather than overwriting the experimental implementation.

The explicitly approved seed42 positive-control attempt
stopped during model loading with Bus error, before any of98planned updates.
See [failure evidence and research limits](bottleneck_diagnostics/REPORT.md).
No retry or new learning claim is included.

A separately approved load-only diagnostic subsequently passed threeCPU file probes
but failed its sole native-pathGPU load during allocator warmup (CUDA OOM).
[Detailed evidence](bottleneck_diagnostics/load_diagnostic_v1/REPORT.md); zero policy
forwards or training updates, no further retry.

Latest: an approved minimal CUDA allocation contrast passed all6requests across
expandable_segments False/True, with no model loading or training.
[Results and limits](bottleneck_diagnostics/allocator_probe_v1/REPORT.md): the earlier
model-loading OOM was not reproduced by this simpler test and remains unresolved.

The subsequent [instrumented warmup and exact-request contrast](bottleneck_diagnostics/warmup_trace_v1/REPORT.md)
captured the failed1720574976-byte model-context allocation; the same float16request
succeeded as a standalone first allocation in both configurations. Root cause remains
unresolved, with no training updates. [Updated authorization](paper/AUTHORIZATION_UPDATE_20261113.md)
allows bounded small experiments directly; large-scale work still requires review.

Latest [host-resource finding](bottleneck_diagnostics/warmup_bypass_v1/REPORT.md):
bypassing warmup still failed during4-bit weight transfer. Windows event2004shows
about99.64%system commit usage near all four loading failures. Further loading
requires adequate host commit headroom; no system settings or user applications changed.
