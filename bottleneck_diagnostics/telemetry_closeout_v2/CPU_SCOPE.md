# CPU-only repair validation

Authorised by the user's 2026-11-14 request to repair closeout and perform CPU checks.
One suite, at most120 seconds plus5 seconds termination cleanup; at most one actual
read-only Windows memory query, timeout10 seconds. All other queries/worker statuses
are injected fixtures. One subprocess verifies default denial; no model process runs.
No torch/transformers/NumPy/weight reads/tokenizer/GPU/network/paid APIs/updates.
Keep all test-case files and logs; maximum16MiB new repair/check artifacts.

Original v1 launch, outputs, consumed attempt latch, failure and authorization stay
unchanged. New launch_v2.py remains default-denied and does not supply a new runnable
diagnostic scope. Future REAL scope must bind this new controller/helper identity.

Final artifacts are checked locally without a host query. A REAL final query receives
10 seconds only if at least10 seconds remain in the original deadline. Reserve15
seconds inside the total deadline for finalisation; reduce worker time accordingly.
Missing, late, low-memory or timed-out telemetry is STOP_NO_RETRY with a durable
controller summary. Neither previous telemetry nor a successful worker overrides it.
