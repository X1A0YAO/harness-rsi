# Pure-Python harness and cost contract, no Executor

Implement only two-slot immutable text replacement/restoration, context/identity
cache keys, split access checks, and a reservation-before-call budget ledger.
Do not provide a model runner or evaluate IFEval responses. Handwritten fixtures
are contract tests, not real-Harness experiments, reward samples or learning data.

One CPU test process,<=60seconds plus10seconds cleanup,<=64MiB explicit fixture
data, no network, Torch/Transformers, model/GPU, paid API or training. No retry of a
failed test execution; preserve source/log/outcome. Exclusive output files. Fail
closed on invalid text/keys, query feedback access, enabled Executor adapter,
resource exhaustion, duplicate stages, missing/over-limit output or stale receipt.

Required checks: restoring one slot is invariant to that slot's proposed text;
other-slot edits remain; runtime-control edits rejected; query tasks cannot enter
training/selection context; cache identity includes fixed Executor/decode/tokenizer/
task/split/verifier/workflow; reserve worst-case output before starting a mock call;
failure keeps the reservation; measured completion can release unused output;
logical cache queries remain charged; exactly two completed stages per episode.

Counters distinguish synthetic call fixtures, real model calls (always0), charged
upper-bound resources, measured completed resources and unknown failed resources.
Passing this contract does not prove sampling independence, tokenization, adapter
isolation, model behavior, verifier correctness or end-to-end runner safety.
