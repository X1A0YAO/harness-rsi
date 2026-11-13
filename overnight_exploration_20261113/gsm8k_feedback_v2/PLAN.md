# Feedback v2: additive token segments, one bounded CPU correction

Reason: completed gsm8k_tokenizer_v1 found that48 parent-output tokens become3503
full actor-input tokens after four-way JSON escaping/retokenization for newline/tab
fixtures. Preserve that evidence. This is a separately counted CPU implementation
correction, not a v1 retry, new model attempt or relaxation of the2048 cap.

Change only actor feedback presentation: build the actual chat template as fixed
pieces plus bounded ID payloads (parent slots<=64 each, four questions<=96 each,
four parent answers<=48 each). JSON is metadata/hash storage, not model content.
Use a specific actor system instruction; fixed Executor/template/parents/score/
28episode/60generation/seed42 proposal remain unchanged. Before either new slot
is sampled, the entire common parent/support context and truncation metadata are
immutable. No query inputs, child-dependent filtering or joint resampling.

UTF8: require a valid complete input sequence, take the token-prefix cap, then drop
trailing token IDs until it decodes without U+FFFD. Keep the largest valid prefix
at an original token boundary. Record requested/kept/trim count; never invent a
replacement character. This is deterministic parent-context processing, not a
gradient operation or edit to the original child sample/logprob.

One process, one local Qwen tokenizer load, <=180seconds+10cleanup, address-space
2GiB, artifacts<=16MiB. <=60SCRIPTED MOCK calls and28synthetic score calls for one
complete pilot flow; no actual model/weights/GPU, real Executor, backward, updates,
network/install/paid API. Old code/import/data/tokenizer SHA must match. On any
unexpected assertion/dependency/resource error, preserve logs and stop; no retry.
Overnight GPU0, aggregate artifacts2GiB and08:00 cutoff remain in force.

Fixed verification: reuse all six active saved v1 feedback types, both target
slots; compute conservative fixed-overhead bounds for both slots and all16 four-
bit correctness patterns. Construct two valid UTF8 raw-byte-token controls for
the SAME emoji🙂:45ASCII IDs+four single-byte IDs (48-prefix cuts three bytes),
and44ASCII IDs+four byte IDs (48-prefix complete). Verify the GPT2 ByteLevel
byte-alphabet mapping against the actual vocabulary/decoder rather than assume
the default tokenizer emits these unmerged sequences. Invalid complete prefix
and an EOS-bearing parent feedback are fixed rejection controls. Do not seek
additional Unicode cases if these controls fail.

Check constructor/segment sums, no-replacement decode, unchanged Executor method,
all original candidate/task/asset hashes, exact support IDs and immutable schema.
The full synthetic flow uses the REAL tokenizer but handwritten non-benchmark
questions and SCRIPTED answers, including newline/tab parent feedback. Assert
28episodes/60mock calls, no extra samples, selected candidate fixed before worse
query scores, original generated IDs/EOS score retained, per-call actor length
<=the conservative segment bound. Independent read-only saved-log audit follows
without tokenizer/backend/scoring reruns. This does not prove model quality,
mask-normalized probabilities, RNG/KV isolation, real throughput or RL/transfer.
