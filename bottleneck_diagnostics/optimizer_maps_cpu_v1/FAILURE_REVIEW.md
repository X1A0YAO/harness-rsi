# CPU optimizer-map check stopped; no model probe

**STOP_NO_RETRY.** The single CPU execution exited1 at analyze.py line76:

```python
assert np.all(error <= allowance) and relative <= .01
```

The script had reached comparison of an independent float64 formula with a Torch
CPU float32 AdamW reference step on disposable tensor copies. It did not create
RESULTS.json, targets.npz or directions.npz. No model instance, GPU workload,
forward, backward, training update or paid API call was started. The shell set
CUDA_VISIBLE_DEVICES empty. Final CUDA-initialized state was not persisted.

## What the log does and does not establish

- Input checkpoint/config hashes, CPU tensor layout/step16 checks, reference
  clipping and three tiny float64 formula checks precede the failed line.
- The full-vector reference loop has five cases in fixed order H/M0/V0/MV0/R.
  At least one and at most five disposable CPU reference steps completed before
  this assertion. The failed case and exact completed count were not logged.
- The predicate combines a coordinate tolerance and a relative displacement
  tolerance. Neither measured value was persisted before asserting. Thus the log
  does not identify which criterion failed, its magnitude, or the relevant map.
- This is a failed validation of this implementation at its chosen tolerance.
  It does not demonstrate that AdamW's mathematical formula is wrong, explain
  the Qwen backward mismatch, or establish any optimizer-history effect.

The missing pre-assert telemetry is an implementation limitation. It should have
been recorded before stopping. The failed source and log are preserved as executed;
they are not patched and rerun. No missing metrics are reconstructed and no
tolerance is relaxed after seeing the failure.

## Requirements for a separately scoped future version

Persist each map name, input/output hashes, clock, both error magnitudes, worst
coordinate with its operation-scale/ULP context, and the reference step count
**before** testing any gate. Distinguish CPU float64 algebra, CPU float32 rounding
and actual GPU optimizer execution; an output-ULP gate can be sensitive near
cancellation, but that is only a possibility here, not a measured failure cause.
Correct the proposed JSON field name `1e10` to `1e_minus_10` before future use.

Only a separately frozen plan may address this measurement gap. The current
attempt is terminal and supplies no accepted perturbation targets. The finite-
response design is consequently **NOT_READY**, and the old long training stays
stopped. The current overnight authorization restricts work after the original
failure to offline analysis and preparation.

## Reproducibility anchors

- Executed source SHA256: `a94a2bfd4393810c61ba690a096b2a13469008890b9504c289cd1c7a756e7a99`
- Plan SHA256: `6271bfad5f00459ca3b054df66ee1af23c4d2bfbe3ee9cf7f047054279dc1d46`
- Failure log SHA256: `06cc5a45d0df0b69ae60e161a34c4c8067982dcdb075f52aa6c98fdbf794233a`
- Original checkpoint/config remain unchanged; anchors are recorded in PLAN.md.
- Exit handle86430 was observed terminal with exit1. No retry or output replacement.
