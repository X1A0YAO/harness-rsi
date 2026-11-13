# One CPU-only Qwen tokenizer preflight for frozen GSM8K orchestration

Question: do the exact frozen GSM8K templates/parent/manual slots fit on all176
candidate IDs, and are token-prefix parent-feedback limits safe after JSON and
whole-context retokenization? Preserve old code; expected diagnostic rejections
are recorded as MODIFY, not hidden by resizing/retrying. No model inference.

One local AutoTokenizer load, existing native Qwen3-1.7B cache/revision, no downloads
or install. One process<=150seconds+10cleanup, address space2GiB, artifacts<=16MiB.
USE_TORCH/TF/FLAX=0, sockets blocked before library import; Python open-audit
rejects weight/checkpoint suffixes. No model instance, GPU, forward/backward,
scoring, parameter updates or paid API. Overnight GPU allowance0/cumulative2GiB/
08:00 new-work cutoff unchanged. Hard dependency/hash/resource/unexpected errors:
save log and stop, no retry or alternative tokenizer.

Frozen imports: gsm8k_pilot_cpu_v1/protocol.py and its old JournalLedger dependencies;
all SHA must match prior CPU result. Data/candidate hashes unchanged. Hash cached
tokenizer.json/tokenizer_config.json/config.json before and after. Implement an
HF codec adapter only (no model backend). Explicit candidate output mask contains
all added control tokens except EOS plus embedding padding IDs absent from the
tokenizer vocabulary; their counts/identity are measured from actual local assets.
This is an unexecuted decoding policy, not a claim about previous experiments.

All176 candidates: parent/manual/each single-slot manual variant, one draft input
and two512-token ASCII draft→review inputs per variant=2112 inputs;352 parent-slot
restoration comparisons. Check source question/rendered-text fidelity (record NFC
normalization if present), bound fixed-piece overhead+64slot+512draft against2048,
and draft independence from review. Do not infer canonical-ID behavior equivalence.

Exactly7 parent-feedback fixtures, repeated identically for the four actual pilot
support IDs, with correctnessbitFalse and NO gold labels/scoring: short numeric
text;512 single-character ASCII tokens;48 repeats of the longest single-token
newline/tab/quote/backslash run among lengths1/4/16/64/128; and a valid complete
UTF8 string whose48-token prefix can split a multibyte character (first eligible
of emoji🙂,汉,€). If no multi-token character exists, record that control unavailable.
No model-output prevalence inference. Call frozen shared/proposer for BOTH slots;
record actual full token length, shared hash and any U+FFFD introduced by prefixing.
Expected 'Actor input cap' rejections are findings, not program errors. Do not
change prefixes/drop cases or regenerate until pass. Any overflow or replacement
char means actor feedback contract needs modification; even none is only fixed
fixture evidence, not proof for every possible generated feedback string.

Masked special IDs, rendering, logprob normalization, actual RNG/KV and model
behavior still require a future reviewed real backend. CPU pass cannot enable
GPU tonight or restart the stopped long experiment.
