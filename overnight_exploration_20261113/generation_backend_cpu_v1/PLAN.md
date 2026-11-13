# Frozen local generation backend: CPU logits/bridge verification only

Implement a manual no-grad generation loop and Qwen-compatible injected-callable
bridge. No model loader or executable GPU entry point is provided. Inspect/hash
the installed Qwen3 forward/cache and torch fork_rng source first. No library or
environment changes. Real model weights, adapters, tokenizer and GPU stay unloaded.

One CPU Torch process<=180seconds+10cleanup; address-space cap8GiB (virtual library
mapping, NOT allocation permission), observed peak RSS<=1536MiB, explicit fixture
tensors<=8MiB, <=128 SCRIPTED callable-forward invocations, artifacts<=16MiB. CUDA
hidden with CUDA_VISIBLE_DEVICES='', lazy initialization made fatal; socket and
Python weight-file opens denied before imports. No language-model instance,
pretrained parameters, backward, optimizer, actual Harness/model scoring, install,
network or paid API. Stop on unexpected errors, one execution, no retry.

Fixed tests: masked float32 log probabilities vs float64 scalar reference for
weights1/2/3 with dominant suppressed logits; BF16-input conversion against its
actual rounded values (not ideal unrounded values); input tensor not mutated;
greedy first-EOS and length termination; explicit cached positions/masks/last-
logits request; cold cache per call and no cache refs after exit; local-generator
replay despite interleaved different streams/greedy calls; global Torch CPU state
restored even if the scripted provider consumes randomness; chosen sequence score
includes EOS. No claim of bitwise GPU sampling/model reproducibility.

Negative controls, fixed before execution: non-default top_k, actor query task ID,
wrong EOS, >64 actor cap, padded input ID; all reject before scripted forward.
Allowed-logit NaN stops and poisons backend; subsequent API refusal is a negative
control, not a new experiment. Trace writer failures before first forward and
after a token stop without retry. Expired deadline prevents calls. An existing
Engine+Journal fixture verifies failed generation keeps512-output reservation.

Persist complete shared/truncation metadata via an additive renderer wrapper,
before returning immutable context. Test successful record and failing writer;
no actor sampling is run. Decode loop request/step/end/failure traces are fsync
durable. Internal token forwards, generated tokens and high-level requests are
separate accounting fields. No cache is shared between requests/roles.

Candidate actual policy remains temperature1/top_p1/top_k0 with fixed output mask,
greedy Executor and sampled Proposer. Logits cast tofloat32 for normalization;
sampling uses exp of those same log probabilities and an explicit per-request
Generator on provider device. CPU tests cannot verify CUDA/QLoRA numerical behavior,
real model latency/memory, GPU RNG, physical cache release or task quality.
An outer host-admission/model-loader/process watchdog is still required; decoder
deadline checks cannot interrupt a hung kernel. Overnight GPU0 and2GiB artifact/
08:00 cutoff remain in force; no budget reset or old experiment resumption.
