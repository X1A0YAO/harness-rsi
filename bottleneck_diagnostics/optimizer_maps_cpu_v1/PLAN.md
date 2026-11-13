# One saved-gradient AdamW mapping audit — CPU only

Use the original seed42 theta16 checkpoint's saved **joint loss gradient**, weights
and sixteen-step AdamW state. Do not use separately measured margin gradients or
construct an arbitrary-weight Jacobian. The old failed numerical gate is unchanged;
this is a separately bounded offline calculation, not a resumed old protocol.

Fixed budget: read before.pt once on CPU, five full-vector CPU AdamW reference steps
on disposable tensor copies (H, M0, V0, MV0 at the preserved clock, and fresh R),
three tiny float64 reference steps, zero model instances/forwards/backwards, GPU,
training updates or paid APIs. CPU reference tensor steps are counted explicitly,
not hidden as zero optimizer calls. No checkpoint or old file is written.

H preserves both moments and step16; M0 or V0 zeros only the named moment; MV0 zeros
both but retains the clock; R resets both moments AND the clock. Thus MV0 is not a
fresh optimizer. Use the original lr1e-5, betas(.9,.999), eps1e-8, decay.01 and norm1
clipping. CPU clipping is an offline reference, not a measured CUDA clip at step17.

Validate the independent float64 formula against actual Torch CPU float32 steps
with the prior coordinate allowance4ULP+1e-10 and relative displacement error<=1%.
Tiny float64 checks must have absolute error<=1e-10. Hash all input/source files.

Prepare three finite-response candidates, all with H's displacement norm: the H
CPU-reference step, negative saved joint gradient rescaled to that norm, and fresh
R rescaled to that norm. Predefine scales0.1and1, form float32 target copies, record
their actual rounded norms; require norm errors<=1%. No temporary model parameter
installations occur in this CPU preparation. Candidate arrays stay local.

One execution, no retry, 180seconds plus10seconds termination grace, explicit extra
arrays/copies<=512MiB and new artifacts<=160MiB. Stop on nonfinite values, hash,
shape/state/clock/layout mismatch or formula/rounding gate failure. On failure,
preserve logs and do not advance to a model run. No GPU model execution is authorized
by this CPU plan or by a future passing CPU report.

Frozen data anchors:

- before.pt SHA256 `5e5da1d61d430c742c355eaff0cb4f271f943c4977c0079efb04feed8436dcd4`
- config.json SHA256 `9d7ce584e4c81aaeef4dcb24d7c5c6b2fcf41c6494e31ed79ff4d9a14c7a4591`
- original weight hash `267bac393839099c5323eb42d118582fe7313f833bb5279a4c6618c1d968408c`

Interpretation: vector changes isolate offline optimizer-state transformations at
one frozen gradient. They do not establish margin responses, a historical training
cause, better RL, actual GPU optimizer equality, or Harness transfer.
