# Single warmup trace v1 — recorded before execution

Purpose: identify the exact allocation request and CUDA state in the original
Transformers model-loading warmup, after basic standalone allocation probes passed.
Authorization: the researcher's verified new standing permission for small-scale
work, documented in [the authorization update](../../paper/AUTHORIZATION_UPDATE_20261113.md).
This is a new finite attempt, not continuation of an old failed output directory.

Fixed scope: existing native ext4model copy, same Qwen3-1.7B bytes and revision,
same NF4/BF16 QLoRA settings, seed42, expandable_segments:True, original initializer.
One model-load attempt; if successful at most8no-grad forwards and16toy monitor
enumerations, checking initialJ against0.07467462021197377with1e-5tolerance.
Zero training/backward/optimizer updates, downloads, paid APIs or new model copies.
Overall timeout600seconds plus30seconds termination grace. Any error stops the
attempt; no bypass of warmup, automatic retry, allocator change or fallback.

PLAN.json freezes sources including the exact installed Transformers loader hash
and all9model-file hashes. CPU_VALIDATION.json tests proxy argument/return/exception
preservation and confirms the original function's globals remain untouched. These
are synthetic tests, not a successful GPU gate. Plan SHA256:
`aa5dc5a844f7c90a92d57493e53d61cff4770bc3af96ebf87617ae5bf8ea0906`.

Instrumentation clones only the original warmup Python function, keeping its same
bytecode, defaults and closure, with a function-local torch proxy. Only its direct
torch.empty call is observed and delegated with unchanged arguments. The real
global torch.empty is never replaced. The Transformers warmup entry point is
temporarily redirected and restored in finally, without changing dependency files.
Record request shape, numel, exact bytes, dtype, device, requires_grad, CUDA free/
total/allocated/reserved/peak values and a full traceback. Logging itself changes
timing and performs resource queries; it is not a guarantee of timing neutrality.

No small tensor pre-allocation is added. This preserves the model-loading context
more closely than the prior uint8probe, but a single temporally separated attempt
cannot establish a general cause. If loading succeeds, that alone does not validate
eight simultaneous gradient graphs or positive-control learning. If it fails, use
the recorded request to narrow investigation without claiming a capacity bound.

Execution command (only once, with the standing-authorization audit record):

```bash
bash bottleneck_diagnostics/warmup_trace_v1/launch.sh bottleneck_diagnostics/warmup_trace_v1/human_approval.json
```
