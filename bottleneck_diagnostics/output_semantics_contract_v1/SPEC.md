# Fixed CPU contracts, v1

This scope is CPU-only: one tokenizer JSON initialization, zero language-model,
GPU, backward, update, network, host-resource-query or paid-API calls. Limit120s
plus5s termination cleanup,16MiB new artifacts. Existing data remains immutable.

EXECUTOR_VALUE accepts one entire ASCII integer/finite decimal/rational payload,
with ASCII whitespace only at the edges, raw<=256bytes, numeric grammar<=128chars.
It reuses the preserved numeric parser, then serializes canonical Fraction text
as `#### VALUE`. Canonical text must still fit the preserved parser. There is no
body extraction, placeholder replacement, coercion from JSON, gold argument or
fallback number. Rejects emit no answer. The original metric remains unchanged.
Format is guaranteed only CONDITIONAL on successful raw parsing; raw acceptance
and unconditional task correctness must be reported separately.

Proposer free text is triaged REJECT/REVIEW/CANDIDATE. Procedural vocabulary and
imperative structure are heuristics, not proof of usefulness or correctness.
Echo is a diagnostic flag, not a universal rejection rule. Stress cases include
plausible but wrong generic algorithms and legitimate paraphrases; preserve errors.
Fixture labels are authored intentions, not independent human ground truth.

The separate operation-ID interface accepts one exact role-compatible ID from
the immutable six-entry catalogue. It cannot parse prose, sample answers, unknown
IDs or wrong-slot IDs. Only a successful lookup renders a predefined instruction;
no rewriting of free text. BASE remains an explicit no-change control. Grammar/
role compliance is testable; real-task utility and improved selection are not.
Neither a heuristic CANDIDATE nor a valid opcode authorises model execution here.

A single Rust tokenizer load decodes complete historical prompts and checks
saved output decoding, full 8-word copy, catalogue lengths and pending paired
input construction. It does not infer new model behavior or alter old scores.
Future execution remains unapproved and requires its own worker/journal CPU
integration, implementation hash binding and fresh resource admission.
