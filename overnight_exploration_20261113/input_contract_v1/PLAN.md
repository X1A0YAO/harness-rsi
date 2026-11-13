# Tokenizer-only input contract — one bounded CPU preflight

Purpose: close a real-task implementation gap without loading Qwen weights. Check
the actual cached Qwen tokenizer/chat template, the unchanged 176 candidate task
IDs, independent proposer contexts, and the draft→review dependency graph. This
does not score task responses or establish model capability/learning/transfer.

One process, one tokenizer load from the existing native cache, no downloads or
environment installation. USE_TORCH/USE_TF/USE_FLAX=0; sockets blocked before library
imports; Python open-audit rejects model weight/checkpoint suffixes. No model
instance, GPU, forward/backward, optimizer, verifier or paid API calls. CPU wall
cap120seconds plus10seconds termination grace, address-space cap2GiB, artifacts
<=16MiB; original overnight total<=2GiB and08:00 new-work cutoff remain in force.
On any import, identity, decoding, length, independence, time or resource failure,
preserve logs and stop with no retry or alternate tokenizer.

Fixed local tokenizer path / model revision:
`/home/lxy/harness-rsi-load-probe-v1/model` /
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
Hash tokenizer.json, tokenizer_config.json, config.json before/after. Pin the actual
installed tokenizer/transformers versions in results. Frozen data and split hashes
must match the existing metadata audit; do not remove/reallocate any candidate ID.

Candidate renderer is explicit, not silently canonical chat tokenization: render
the actual chat template with thinking disabled, tokenize its fixed pieces, insert
canonical per-slot token IDs and the draft's retained generation IDs as bounded
segments. A64-token slot and512-token draft give additive exact upper bounds. The
task text is preserved byte-for-byte. Draft input never reads the review slot;
review input reads task, review slot and draft IDs, not draft guidance separately.
Input hashes include the final token-ID list and renderer identity. Same decoded
text is insufficient to identify a model request under alternative tokenizations.

Each proposal context receives task and the SAME immutable parent, plus only the
target slot name. It cannot read another sampled child. Independent per-slot
validation canonicalizes decoded text and rejects empty, special-control-token,
or >64-token text to that slot's parent. No joint rejection/resampling; original
sample/logprob would still need preserving in a future trainer (not implemented).

Fixed checks on all176 candidates: parent slots, one fixed alternative per slot,
both alternatives, both parent-restoration cases, two512-token ASCII draft fixtures;
task/template decoding fidelity; draft invariance to review changes; proposer
context invariance to other sampled children by API construction; upper bounds
under input2048/output512 for Executor and input2048/output64 for Proposer. Three
per-slot invalid fixtures (empty,65 repeated tokens, chat control) are checked
without model sampling. Record canonical-full-string tokenization differences
rather than demand identical segment IDs. A difference is a renderer distinction,
not a model error. No entropy, gradients, response quality or throughput estimates.

PASS means this explicit candidate input contract fits and dependency checks hold.
It does not prove adapter/RNG isolation, generation correctness, physical KV/cache
reuse, reward utility, sampler score handling or readiness of a real runner.
