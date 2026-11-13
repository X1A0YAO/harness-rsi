# Durable budget journal and actual task-ID binding — CPU contracts only

This is a new, dependency-free hardening check for limitations found in the passed
contract_v1 prototype. It does not retry the failed verifier environment or optimizer
audit. No model/Executor/verifier, package install, network, GPU or training.

Freeze contract_v1 core hash from its RESULTS.json and candidate split SHA256
bd948ed9bdb3f099f06736bec317172afffc8c97ab2175fd6bc5807c2e7cd126.
Use those actual IDs to reject query disguised as training/support. Serialize
independent request metadata before returning it. Do not claim actual stochastic
independence or content-leakage protection from an ID registry.

Persist a full immutable state snapshot with sequence/previous-hash chain and fsync
before reserve/start methods return. Enforce receipt-derived budget conservation.
Read-only recovery must retain started/failed worst-case reservations; it cannot
restart any call. Refuse an existing journal for a new writer. On a persistence
failure poison the writer and refuse future operations. The chain is an integrity
check, not cryptographic protection against a party rewriting all records.

One test process<=60seconds plus10seconds cleanup;<=64MiB explicit fixtures and
<=16MiB outputs. Handwritten events with frozen metadata IDs only. Test task-ID
spoofing, two-pass success/cache, immutable prior snapshots, pending/failed budget
recovery, duplicate-writer refusal, torn/tampered journals, recomputed-hash budget
inconsistency and injected fsync failure. Persist all fixtures/results; no retries
or removal of prior artifacts. Failure stops this scope, not a license to run a
model. Passing does not prove actual process crash/power-loss durability or a full
experiment runner. Respect the existing08:00night start cutoff.
