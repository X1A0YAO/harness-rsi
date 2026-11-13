# Positive controls — approved attempt stopped during loading

Read [REPORT.md](REPORT.md) and [EXECUTION_STATUS.json](EXECUTION_STATUS.json) first.

Follow-up: [load-only diagnostic review](load_diagnostic_v1/REVIEW.md) adds read-only
header/index evidence and a bounded, unexecuted native-filesystem load proposal.
It requires separate approval and does not resume the98-update experiment.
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
