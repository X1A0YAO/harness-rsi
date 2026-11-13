# Positive controls — approved attempt stopped during loading

Read [REPORT.md](REPORT.md) and [EXECUTION_STATUS.json](EXECUTION_STATUS.json) first.

Follow-up: the separately approved load-only diagnostic completed threeCPU reading
probes, then failed its singleGPU load in caching_allocator_warmup with CUDA OOM.
No forward or training update occurred. See [the execution report](load_diagnostic_v1/REPORT.md).
The [original review](load_diagnostic_v1/REVIEW.md) is preserved as pre-execution context.

Read-only source follow-up explains why the enormous reported memory number is
consistent with an unavailable NVML sentinel. The separately approved
[allocation-only contrast](allocator_probe_v1/REPORT.md) completed all6requests
successfully in both configurations. It did not reproduce OOM, load a model or train.
The original model-loading failure remains unresolved.

Latest: [instrumented warmup plus exact request contrast](warmup_trace_v1/REPORT.md)
reproduced the model-contextOOM at1720574976bytes, while two fresh standalone
first-allocation requests of the same float16size passed. No training occurred.
New small-scale work follows the verified [standing authorization](../paper/AUTHORIZATION_UPDATE_20261113.md);
large experiments still require explicit approval.

Latest: [warmup bypass plus Windows commit evidence](warmup_bypass_v1/REPORT.md)
failed later during actual4-bit weight transfer (24MiBrequest). Four loading failures
coincide with Windows event2004and about99.64%system commit usage. FurtherGPU loading
is gated on host commit headroom; no OS settings or user apps were changed.
On2026-11-13the researcher explicitly approved the98-update scope. The single attempt
terminated with Bus error during checkpoint loading, before any gate or update.
No retry, learning curve or model-performance conclusion is available. Raw manifest
still says RUNNING because fatal signal7 prevented cleanup; the process is verified ended.

The text below describes the preserved pre-execution review package, not current status.

Start with [IMPLEMENTATION_REVIEW.md](IMPLEMENTATION_REVIEW.md) and
[the frozen unapproved contract](RUN_CONTRACT.json). CPU validation is complete;
at publication no model had been loaded or trained for this package. Existing experiments are unchanged.

- `harness_rsi_bottleneck_diagnostics.py`: CLI, with approval-before-runtime import.
- `objectives.py`: two differentiable objectives and monitoring metrics.
- `test_cpu.py`: numerical and admission checks, CUDA disabled.
- `contract.py` / `RUN_CONTRACT.json`: fixed scope, source hashes, approval validation.
- `runtime.py`: unexecuted four-stage CUDA implementation,98updates maximum.
- `validation_20261113_a/`: preserved CPU mathematical results and denial fixture.
- `launch_approved.sh`: future execution wrapper, only after actual human consent.

Executed commands (WSL Ubuntu, project `/mnt/d/Proj/harness-rsi`):

```bash
bash bottleneck_diagnostics/validate_cpu.sh
bash bottleneck_diagnostics/check_preflight.sh
```

Those use the existing training environment for CPU PyTorch tests, install nothing,
and do not call the model initializer. Do not rerun an existing validation directory
or modify frozen source after validation. If a revision is needed, preserve this
attempt and prepare a new explicit version and review contract.
