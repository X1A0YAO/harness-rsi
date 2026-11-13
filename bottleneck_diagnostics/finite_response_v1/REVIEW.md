# Direct finite-response diagnostic — NOT_READY, not authorized or run

This is a replacement *question*, not a continuation of the stopped six-hour
experiment. No model-loading or GPU implementation is executed. The current
night-only instruction permits offline preparation after the original failure;
the GPU scope below is only a proposal for later review.

## Why this measurement

The separate-margin Jacobian fails the original joint-gradient reconstruction gate.
Repeating arbitrary-weight projections cannot validate actual probability changes.
Instead, one can temporarily install a few precisely specified parameter targets
and directly evaluate all four states. This avoids Jacobian reuse altogether.

Use the original theta16 joint loss gradient, weights and sixteen-step AdamW state.
These already exist in probe16/before.pt. No new backward is necessary. Freeze three
directions, at equal *rounded* displacement norm:

1. RAW_NORM_H: negative saved joint loss gradient, rescaled to the historical
   AdamW reference displacement norm.
2. H: CPU-reference AdamW step retaining both moments and step16.
3. RESET_NORM_H: a fresh-state, step1 AdamW reference direction, rescaled to H's norm.

CPU-only M0/V0/MV0 calculations can describe moment/counter changes separately, but
without forward observations they are vector transforms, not measured policy
responses. Both-zero-at-step17 is not a fully reset optimizer. Norm matching keeps
directional comparisons from being just step-length comparisons; it also means
RAW and RESET targets are not their default optimizer steps.

## Blocking prerequisite

The first CPU-reference mapping implementation failed its strict formula/rounding
gate and stopped. See [failure review](../optimizer_maps_cpu_v1/FAILURE_REVIEW.md).
There are no accepted targets. Before this proposal becomes executable, a separately
scoped CPU validation must preserve per-case diagnostics, resolve the failure,
verify each candidate target/hash/norm, and freeze source/input hashes. Do not
approve or execute an incomplete target generator on the strength of this document.

## Proposed GPU budget, not currently approved

| Item | Hard cap |
| --- | ---: |
| Seed / model |42 / existing Qwen3-1.7B NF4 QLoRA, unchanged base |
| Base model loads / initial checkpoint installs |1 /1 |
| Baseline all-pair forwards |8 |
| Three targets × scales0.1and1 × eight pairs |48 |
| Final restored-baseline forwards |8 |
| Total top-level forwards / input tokens |64 /4704 |
| Backwards / new gradient measurements |0 /0 |
| Temporary LoRA perturbation installations |6 |
| Restore installations after each perturbation |6 |
| Optimizer objects / optimizer steps / persistent training updates |0 /0 /0 |
| New real Executor evaluations / paid API calls |0 /0 |
| Wall time / termination-only grace |600s /10s |
| Extra working arrays / artifacts |512MiB /256MiB |

**Zero optimizer updates does not mean zero parameter writes:** the six temporary
LoRA interventions are explicit, then restored. No perturbed adapter is promoted
as a trained result. The existing checkpoint file is never edited. No scales,
directions, repeated loads or alternative kernels may be added on failure.

Use the existing offline native cache, original loader/attention and same prompts,
action tokens, base revision and LoRA layout. Eval/no-grad forward mode and saved
RNG are fixed for each block. Model probabilities are measured at every pair;
checkpoint-internal recomputation is absent in these no-grad forwards.

## Resource, identity and stop rules

- Before worker/GPU imports: validate complete approval/manifest/input/source
  hashes, exclusive output directory and no competing worker; Windows commit
  headroom must be readable and>=12GiB. Stop below2GiB or on unreadable telemetry.
- Validate existing native files/dependencies, names/shapes and original LoRA hash.
  Baseline probabilities must reproduce the saved table within1e-5 before any probe.
- Before each installation check target hashes, float32 finite values, max artifact
  size, counters and deadline. Use target arrays frozen by a passing CPU audit.
  Actual rounded target norm must be within1%of the prescribed scaled H norm.
- Restore the exact original tensors after each block and verify the original
  hash. On any exception restore if possible, save failure, terminate the owned
  process group and stop; cleanup cannot launch more inference or extend the cap.
- Final restored probabilities must agree with baseline within1e-5. Any gate,
  OOM, dependency, time/resource or restoration failure stops the diagnostic,
  without retry, new directions or resumed training. A scientific null result is
  reported; it does not authorize changing scales or launching another run.

## Analysis fixed before execution

For every target/scale retain both raw action logits, all eight correct probabilities,
correct margins, per-state exact J, uniform J, entropy, wrong-confidence mass,
parameter target/hash/norm and actual wall time. Persist each block before gates.
The reward stays unchanged; closed-form J uses saved probabilities and no additional
model call. Do not substitute greedy reward for expected reward.

Report raw delta-margin/delta-q at both scales. For a descriptive sign label use
`tau_margin=max(1e-5,5*abs(final_restored_margin-baseline_margin))` for that pair;
values within the threshold are unresolved. This is a deterministic drift screen,
not a confidence interval, error theorem or infinitesimal derivative validation.
Keep all values even if unresolved; no aggregate positivity test is required to
report a completed measurement.

- If RAW already reduces a weak pair at both scales above the drift screen,
  that is a local adverse finite response without optimizer history. It does not
  identify all sources of the historical regression or rule out numerical effects.
- H versus norm-matched RESET probes the local effect of optimizer state on this
  frozen gradient. A difference concerns this intervention, not the entire past
  trajectory. Partial M0/V0 transforms without forward probes cannot assign causal
  shares to first and second moments.
- If only scale1 shows a sign change, finite-step/nonlinear response remains a
  candidate. If neither scale clears the screen, report insufficient resolution.
- Even a clean result does not establish credit variance, total-cost learning
  efficiency, real Harness improvement, proposer transfer, or permission for long
  training. Those remain separate stages requiring their own frozen designs.

Current decision: **MODIFY / OFFLINE_PREPARATION_ONLY**. Resolve the CPU reference
gate and review a concrete implementation before seeking model execution approval.
