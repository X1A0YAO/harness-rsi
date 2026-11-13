# S-CLOO Clip/KL stability pilot: frozen method before GPU training

Synthetic follow-up only: four states, two independent binary component actions. No paid API, real Executor, new model download, or changes to reward, prompts, action tokenization, or round-1 artifacts. Original entry point remains unchanged; the new entry point imports its model initializer, prompts/action-logit interface, targets and reward.

## Objective

For each rollout group G=4, sample independent actions under the current old policy. Cache detached sampled-action log probabilities, actions, returns and component credits ONCE. Preserve these for K=4 optimizer epochs. S-CLOO selects one component uniformly per bundle, with credit `2*(R(full)-R(deleted))`; unselected component credit is zero. Outcome uses the original group-centered/population-std-normalized return broadcast to both components. All arms divide the summed policy surrogate by G, not 2G.

`rho_ij = exp(logp_current_ij - old_logp_ij)`

`u(rho,A) = rho*A` for Clip off (`epsilon=None`), otherwise `min(rho*A, clamp(rho,0.8,1.2)*A)`.

`policy_loss = -sum_ij u(rho_ij,A_ij)/G` (only the chosen component is nonzero for S-CLOO).

`KL_loss = beta * mean_j sum_a p_current_j(a)*(log p_current_j(a)-log p_ref_j(a))`.

Use float32 log-softmax over ONLY the restricted {0,1} distribution. KL is in nats and differentiates through both current components, including components without active policy credit. Frozen reference tensors are detached. No second large model is loaded.

Reference cache contains all eight state-component distributions from the COMPLETE initial policy before any update. It is never refreshed to pi_old. A future SFT version would require its matching initial SFT policy as reference. Current old-policy caches refresh once per new rollout group, never within K epochs.

Positive-A effective clipping is rho>1.2; negative-A effective clipping is rho<0.8. Ratios outside the interval alone do not establish objective clipping. Zero-A terms cannot be effectively clipped. Off arms log potential sign-aware clipping separately, but actual effective clip fraction is zero. Epoch ratios are logged before each step AND after each step; epoch>=2 is after the first optimizer step on the same cached rollout.

## Controlled settings

- Qwen/Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; existing local model/cache only.
- Original NF4 double quant, BF16, SDPA automatic backend, q_proj/v_proj LoRA rank 8, alpha 16, dropout 0.0, AdamW lr 1e-5, max gradient norm 1.0, G=4.
- 24 groups and K=4 for ALL SIX arms: S0 no clip/no KL; S1 clip .2/no KL; S2 no clip/KL .02; S3 clip .2/KL .02; O0 no clip/no KL; O3 clip .2/KL .02.
- Same automatic SDPA and deterministic warn-only settings as round 1; existing nondeterministic-backward warnings will be retained, not represented as bitwise reproducibility.
- For a seed, use `Random(seed+2003).shuffle([00,01,10,11])`, repeat that fixed order six times. Each state occurs six times, identical across arms.
- Proposal generator is a dedicated CUDA generator seeded seed+1009; deletion uses independent Random(seed+1000003). Model initialization uses original torch seed. No proposal draws or reward calls inside optimizer epochs.
- Load original initial model once per seed; keep frozen base untouched, clone the initial LoRA tensors to CPU, restore those exact tensors and create a fresh AdamW optimizer before EACH arm. Verify initial adapter hashes, J and reference KL. No arm uses a trained adapter as warm start.
- Compute eight reference distributions once, reuse exactly across arms and seeds. Initial J must match 0.0746746202 within 1e-5; no tuning if it fails.

## Gates and resource limits

Pure CPU toy tests check signed clipping values/finite differences, KL identity/nonnegativity/finite-difference gradients, detached reference, ratio=1 gradient equality, four optimization epochs with fixed caches, exact J vs enumeration, original S-CLOO identity and None semantics. Real-model first epochs also compare clipped/unclipped policy losses and logit gradients; equality propagates to parameters through the same logits by the chain rule. These checks do not require two additional model backward passes.

GPU smoke: S0 and S3, each two groups × K4 = eight optimizer steps, exactly 16 training evaluator conditions. Then seed42 six arms. Continue seeds43/44 only if seed42 gates pass, six-main-run time <=2700 seconds, and peak reserved <7GiB. Overall driver has a 10800-second outer timeout. No epsilon/beta/K/lr/model tuning, no extra seeds, no retries on NaN/reference leakage. Any OOM/failure is preserved and stops the driver for bounded diagnosis. Clip may be a null intervention; that is a result, not a reason to change epsilon.

## Monitoring and budgets

Per epoch, recompute exact uniform four-state J, each state's correct-action probabilities, entropy in bits, KL to reference, and wrong-confidence metrics AFTER the optimizer step. Loss/gradient/ratio-before-step fields refer to the preceding update; ratio-after-step is explicit. `wrong_confidence_mass = mean(max(0,0.5-q_correct))` over eight component-state pairs; also count pairs where wrong-action probability exceeds .8. Threshold is a diagnostic, not a training parameter. Entropy alone does not measure correct confidence.

J uses the unchanged reward's closed form `0.7*(q0+q1)-0.7+0.25*q0*q1`, validated against all four action combinations. Monitoring does not call the synthetic reward verifier, and is separately GPU work; no training evaluator calls are added by K epochs. S arms use 192 conditions, O arms 96; both use 96 optimizer updates. All-state KL is a monitor, while the loss's KL uses the current rollout state, averaged over components.

Primary curve uses prespecified group checkpoints 0,4,8,12,16,20,24 and actual cumulative evaluator conditions. Report trapezoidal AUC and AUC/budget. Within S compare the same [0,192] domain; within O [0,96]. Cross-method comparisons use explicitly interpolated common [0,96] AUC, acknowledging different optimizer/group counts and advantage normalization. Do not compare raw areas across different budget domains as if matched. Final J, wrong-confidence mass and effective clipping accompany AUC. Three seeds are descriptive pilots, not confirmatory significance.

## Scope of mathematical claims

This is factorized PPO-style custom loss, not official TRL GRPO/PPO. Component-wise ratios are prescribed instead of the joint product ratio. With K>1, the other component can drift while old credit stays fixed, so do not claim unbiased full-joint importance sampling or monotonic improvement. Original sparse-LOO identity applies to independent-action score gradients at the old policy, before clipping/AdamW, not generally to this clipped multi-epoch objective. Clip is not a hard bound on all policy changes; shared parameters, other terms and optimizer steps may move ratios beyond the interval.

The new balanced schedule and K=4 differ from round 1. Cross-round score changes cannot be attributed uniquely to Clip or KL; only the six-arm within-pilot contrasts address those interventions.

## Small interface diff (excerpt, not a full-file patch)

```diff
- loss = -(logp_sampled * advantage).sum() / G
- loss.backward(); clip_grad_norm_(params, 1); optimizer.step()
+ old_logp = rollout_logp.detach().clone()  # same sampling policy
+ for epoch in range(4):
+     ratio = exp(logp_current_sampled - old_logp)
+     policy_loss = -surrogate(ratio, advantage, epsilon_or_None).sum() / G
+     loss = policy_loss + beta * categorical_KL(current, frozen_initial_reference).mean_components()
+     loss.backward(); clip_grad_norm_(params, 1); optimizer.step()
+     # Cache immutable, no new rollouts/verifier calls, exact-J/ratio/KL monitoring
```
