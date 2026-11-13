# Implemented path diagnostic — ready for review, not executed

This is the concrete implementation of [PATH_REVIEW.md](../gradient_mismatch_cpu_v1/PATH_REVIEW.md), whose hash is frozen with the source, saved checkpoint and prior CPU fixture in MANIFEST.json. **No Qwen load, GPU operation or execution directory has been created.** The six-hour experiment remains stopped and is not resumed by this implementation.

## Exact reviewed scope

- One original Qwen3-1.7B NF4/BF16 load; install only saved t=16 LoRA weights once, verify all names/shapes and the recorded parameter hash.
- Path A: eight pair forwards, one logit derivative and one joint model backward. Actual float32 upstream weights are detached and reused by B/C.
- Paths B/C: eight pair forwards and eight model backwards each, fixed order, same checkpoint RNG restored before each path. No optimizer, step, clipping change, parameter perturbation, extra evaluation, paid API or model download.
- Total caps: **24 forwards,17 backwards,1 logit-only derivative,1764 input tokens,0 updates**. Each forward also verifies all two-action probabilities against the saved t=16 monitor to1e-5.
- The loader, SDPA and reentrant checkpoint behavior are unchanged. Checkpoint-internal recomputation belongs to backwards, not extra pair queries. Parameters are hashed after every path and must remain unchanged.
- Ten-minute execution limit, ten-second termination-only grace; host commit admission≥12GiB and stop below2GiB/unreadable counters. The reused supervisor targets only the owned process group, with parent-death protection.
- Gradient arrays remain local (combined size below256MiB); all output≤512MiB. The fixed tensor dimensions bound the explicit CPU analysis arrays below512MiB. Framework/model baseline memory is not included in that extra-array limit and is covered by host-pressure monitoring. Actual feasibility is untested.

## CPU evidence and checks completed

The frozen [tiny CPU fixture](../backward_scaling_cpu_v1/REPORT.md) validates float64 path algebra to4.83e-17 absolute and records lower-precision differences without requiring a chosen ordering. This fixture is not a validation of the Qwen kernel behavior or VRAM feasibility.

All implementation Python sources compile and launch.sh passes bash syntax checking. [CPU_ADMISSION.json](CPU_ADMISSION.json) records four fresh-process rejections: absent approval, explicitly false approval, mismatched manifest, and wrong scope. Every rejected child reports that neither Torch nor the GPU worker was imported. The read-only check command validates frozen source and input hashes and reports `READY_NOT_AUTHORIZED`. No execution folder exists.

The false fixture [DENIED_TEST_ONLY.json](DENIED_TEST_ONLY.json) is not permission. No approved:true record has been made. A future genuine approval must identify this manifest SHA-256:

`28423d2d0017a074afa0c1e36390044376ee9e6541eb0f88311d043501e89a05`

This record is an audit gate, not cryptographic proof of consent. The operator must quote an actual user approval rather than fabricate one from an automatic goal continuation.

## Invocation after explicit review

Read-only preparation check (already run):

```bash
python3 -m bottleneck_diagnostics.backward_scaling_probe_v1.controller --check
```

Only after the corresponding genuine approval is recorded, the launch form is:

```bash
bash bottleneck_diagnostics/backward_scaling_probe_v1/launch.sh /absolute/path/to/actual_approval.json
```

Do not use the denied test record. The launcher and execution directory are exclusive-create; failure stops without retry, kernel/precision changes or extra paths. The parent and worker both validate approval/source/input hashes before GPU imports. Budget, hashes, probability reproduction, finite gradients and parameter invariance are fatal checks. A failed diagnostic cannot trigger the old long-training pipeline.

## Interpretation still prospective

The implementation reports A/B/C discrepancy and per-parameter summaries. If B's relative error is at most half C's, it records the prespecified descriptive scaling signal; a single endpoint does not establish the unique cause or significance. No new measurement is required to pass the historical5%training gate to be reported, and passing any measurement does not approve renewed training.

The scalar-weighted B rows are not an arbitrary-weight Jacobian. They cannot be repurposed for CE/NoQ/AdamW counterfactuals without additional numerical justification. The [qualified manuscript](../../paper/NUMERICAL_CLAIM_QUALIFICATION_20261113.md) keeps that distinction explicit.
