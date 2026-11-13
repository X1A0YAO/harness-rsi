# CPU-only pilot orchestration implementation

Implement the concrete28-episode/60-generation zero-training design in the GSM8K
candidate review, without a real inference backend. Reuse frozen contract_v2
JournalLedger; adapt task-ID authorization through a new registry, do not edit
old code. Freeze parent/manual text, output contract, EOS/token/score semantics,
immutable paired proposal requests, support selection before sealed-query access,
and call-before-reservation accounting. This is not GPU pilot authorization.

One stdlib CPU test process<=120seconds+10cleanup, <=256 MOCK backend invocations,
<=128 synthetic scoring calls, artifacts<=32MiB; no tokenizer/model/torch/GPU,
real Executor, training, installs, network or paid APIs. Source questions may be
read for catalog/ID checks, but all workflow outputs/scores use clearly labeled
handwritten fixtures, not benchmark answers or actual model performance. Preserve
all failures/logs, one execution only, no retry. Overnight2GiB/cutoff rules apply.

Tests exercise complete support→four independent slot generations→selection→query,
query-swap invariance, fixed ties/cache duplicates, low-validity stop, query access
before selection (even with a primed cache), query IDs in actor context, failure
after start retaining worst-case output, token usage mismatch, insufficient call
budget preventing backend invocation, invalid terminal/control IDs, and durable
request-write failure before backend invocation. Preserve separate ledgers for
each fixed fixture case. Cross-check every ledger by read-only recovery and counts.

Generated output includes terminal EOS in measured cost and proposer logprob sum;
strip exactly one final EOS for effective text/draft relay. EOS only at the end;
length termination requires exactly the cap. Other special/control IDs are banned
in the candidate sampling policy; violation stops. Slot validity is independent,
canonicalized text<=64tokens with original raw IDs/logprobs retained. Four slot
generations are always attempted unless a hard failure; <2 valid stops before
other support/query evaluations. No resampling or budget backfill after cache hits.

Production still requires actual Qwen tokenizer length/preflight, model/backend,
mask-normalized logprob verification, RNG/KV isolation and host admission. Mock
pass does not validate any of these or enable GPU tonight. The exact input/output
token budgets from review are122,880/28,928; there is no byte-to-token substitution.
