# Bottleneck diagnosis proposal v1 — NOT RUN / NOT AUTHORIZED

Purpose: separate failure to express/read out the conditional rule under this fixed
interface from failure of the sampled RL/optimization procedure. This is a review
proposal. It does not authorize a GPU load, teacher training, restarting seed43,
additional seeds, changed reward or larger models.

## Fixed interface and proposed finite scope

Use the exact Qwen3-1.7B revision, NF4/BF16 QLoRA r8/alpha16 q_proj/v_proj, dropout0,
thinking=False, existing prompts and restricted0/1tokens. Keep AdamW lr1e-5and norm
cap1, deterministic warn_only and the existing4state distribution. Restore identical
initial tensors and use separate output directories. No paid API or real executor.

Proposed initial scope if approved: seed42only; two diagnostic objectives, at most
48updates each. A one-update implementation/memory gate precedes each run, on a
separate initialization and output; this would add exactly2gate updates, so the
maximum proposed scope is98updates, not an uncounted warm-up. No seed43/44 extension,
step tuning or size sweep is included in that approval. All four states and both
components are included in each objective so the known finite diagnostic target is
explicit; this is deliberately extra information, not online reward efficiency.

## Diagnostic objectives

1. **Correct-label supervised control**:
   `L_CE = -(1/8) sum_state sum_component log p_theta(correct | state,component)`.
   Labels are known oracle labels. This establishes whether this finite interface can
   be fitted within the proposed training budget, not whether RL discovers the rule.
2. **Exact-expected-reward control**:
   `L_J = -(1/4) sum_state [0.7(q0+q1)-0.7+0.25q0*q1]`.
   Backpropagate through the full binary probabilities. Cross-check J and its logit
   derivative against existing enumeration before any parameter update. This bypasses
   action/credit Monte Carlo noise but uses oracle reward structure and cannot be a
   cost-fair deployable baseline.

Both use one combined backward and optimizer step per update. If eight differentiable
forward graphs exceed the available memory, stop and disclose; do not silently change
precision, accumulation, batch normalization or learning rate. A revised mathematically
equivalent accumulation protocol would require explicit review and an implementation
gate. All trainable tensors must remain on CUDA; no CPU fallback.

## Predeclared readings and thresholds for review

Monitor at0and every4updates plus final: exact J, all8correct probabilities and
entropies, probability of output1, raw/clipped parameter norm, loss and elapsed time/
VRAM. Proposed **finite-budget positive control** criterion: all8correct probabilities
at a recorded checkpoint are at least0.80 (which implies J>=0.58). Always report the
full trajectory and final state, not just the best checkpoint. Secondary: final J,
minimum correct probability and PROMPT discrimination
`D0 = mean p(action1 | desired1) - mean p(action1 | desired0)`.
Common output0preference without conditional discrimination must not be described as
learning XOR. Document component1discrimination separately.

Stop immediately on NaN/Inf, incorrect label or exact-gradient gate, reference/source
mismatch, CUDA failure/OOM or48main updates. Preserve partial logs and true exit code;
do not retry, retune or change budget based on the observed endpoint.

## Interpretation boundaries

If these controls succeed, the interface can express the known mapping under extra
information in this finite budget; it does not prove which RL factor failed. If they
fail, the combination of model/interface/LoRA/optimizer/budget failed to meet the
criterion; **finite-step failure is not a capacity impossibility theorem**. If CE
succeeds and exact J fails, objective/optimization differences remain. If both succeed,
measuring sampled-gradient/optimizer interactions becomes more informative. No control
is counted as a fair algorithm win and no test outcome automatically approves a new
method, real Harness or large-scale experiment.

Costs must include8pair forward probabilities per update and monitor, backward/optimizer
time and any CPU oracle enumeration separately from historical training-evaluator counts.
Freeze source/dependency hashes, gate/main separation and completed/partial run manifests
before any approved execution. These proposed counts and thresholds are unexecuted and
remain subject to researcher review; changing them before approval creates a new version.
