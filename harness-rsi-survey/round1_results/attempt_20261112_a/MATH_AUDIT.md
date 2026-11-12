# Round-1 S-CLOO mathematical and implementation audit

This is a two-component contextual bandit with four repeated ID states, not a real harness executor.

For independent actions `a0 ~ pi0(.|s)` and `a1 ~ pi1(.|s)`, including when both distributions share model parameters,

`grad E[R] = E[sum_j grad log pi_j(a_j|s) R(a0,a1)]`.

For a fixed component j, its deletion baseline `R(a_-j, None)` is independent of `a_j` conditional on the state and other action. Its expected score contribution is zero. Independently sampling `J` uniformly and multiplying its component's score by `2 * [R(a)-R(a with J deleted)]` therefore yields the same expected gradient. The propensity cancels as `0.5 * 2 = 1`.

The supplied self-test passes. The independent `audit_math.py` explicitly enumerates four bundles and both deletion indices for all four contexts and three logit pairs, comparing 24 gradient coordinates with central finite differences and the unnormalized full-return score gradient. All pass at absolute tolerance 1e-8. It also verifies deleting both components gives zero and the valid action 0 is not deletion.

Source review confirms:

- Component prompts receive only the common `(x,y)` state and component index. No sampled action of the other component enters a prompt.
- Each component samples G independent draws from its restricted two-token distribution, and the two sample lists form G bundles.
- `state_rng` and `credit_rng` are independent RNG objects. Uniform component deletion uses exactly one `randrange(2)` call per bundle.
- S-CLOO assigns its inverse-propensity weight only to the selected component's log-probability; the other component's weight is zero for that bundle. Summed gradients divide by G once.
- Outcome-only broadcasts one group-normalized return advantage to both component log-probabilities. Their gradients sum to the joint score gradient.
- Rollout and scoring use the same weights, with LoRA dropout 0. Gradients are accumulated for both components before a single optimizer update.

Limits: the identity concerns the expectation of the unnormalized S-CLOO score estimator before gradient clipping and AdamW. It is not a theorem about AdamW updates, convergence, or the group-standardized outcome baseline. Group centering uses the sampled returns themselves, and division by their standard deviation further changes the estimator. This remains the prescribed GRPO-style group-normalized REINFORCE comparator, not full GRPO/PPO. The proof does not extend to autoregressive dependent edits or PPO clipping. Prompts explicitly reveal the target rules; only feasibility and telemetry can be assessed. No reward, action space, learning rate, group size, or step budget was changed.
