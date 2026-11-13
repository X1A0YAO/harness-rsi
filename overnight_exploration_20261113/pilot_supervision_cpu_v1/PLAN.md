# Admission, single-load latch and owned-process supervision — CPU fixtures only

Implement a stdlib supervisor with the SAME candidate1800s global clock (starting
before admission/loading), admission>=12GiB Windows commit headroom, stop<2GiB or
unavailable telemetry. There is no real-model worker, real authorization or GPU
execution entry point in this scope. No system/pagefile/process settings changed.

One CPU verification process<=90seconds+10cleanup; <=12Linux dummy subprocesses
including an independently owned sentinel; at most one actual read-only Windows
memory query with10s timeout. No Torch/tokenizer/model imports, weights, GPU,
actual Executor, training, installs, network or paid API. CPU artifacts<=16MiB and
overnight aggregate<=2GiB. One execution, no retry; preserve all logs/failures.
No new experiment after08:00 China. The night GPU allowance stays0 even if the
real host memory observation passes. Low/unknown observation is reported, never
used to start a model or to retry the query.

Freeze these tests: low/unknown admission prevents worker creation; dummy success;
worker exit5; runtime pressure; runtime telemetry error; deadline on TERM-resistant
root+child; root exits0 leaving a TERM-resistant child; outside sentinel remains
live throughout all cleanups. Cleanup uses pidfd_send_signal after PID start-time,
PGID/SID and inherited nonce-hash revalidation; never pkill/killpg/kill-all-WSL.
Zombie entries are reported separately from live processes. Unsupported pidfd,
unreadable/changed ownership or unreaped live descendants causes STOP without
signaling unconfirmed processes. This is Linux/WSL-only, single supervisor.

Each normal worker is launched start_new_session with a direct-parent-death guard.
Dummy grandchildren have finite self-timeouts; the intentional orphan omits that
guard to test cleanup. No promise of arbitrary descendants surviving supervisor
SIGKILL being cleanable automatically. Cooperative signal handlers/finally cover
ordinary interruption; a real outer watchdog and ownership inventory still matter.

Single-load latch: denied authorization calls no callback; success/failure consumes
an exclusive marker BEFORE callback; subsequent calls refuse. Use two pure Python
fake callbacks, zero model loads. Marker is an idempotence aid, NOT cryptographic
proof of user approval. Future real launch must bind explicit reviewed scope,
source hashes and budget; old six-hour/diagnostic approval cannot authorize it.

Read the existing frozen resource_load_v1 controller/host_snapshot.ps1 for source
compatibility; reuse only its read-only memory functions and PDEATH helper, not
its process-group-kill supervisor. Actual host query is an observation after
dummy tests, not a deployment/feasibility result. A read-only audit/complete trace
archive follows, with no repeat subprocess grid or second Windows query.
