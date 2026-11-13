# Optional warmup bypass isolation — scope recorded before execution

One native-path model load, at most8no-grad forwards and16toy monitor enumerations,
zero training/backward updates. Same frozen model bytes, QLoRA configuration,
seed42and expandable_segments:True. Temporarily replace only the optional
Transformers caching_allocator_warmup with a logged no-op, then restore it in
finally. This does not modify any dependency file or the original training source.

Rationale: the original warmup failed twice at an allocation that succeeds as an
isolated exact first request; the warmup is a loading-speed preallocation, not a
weight transformation. This new attempt tests whether actual weight loading and
initial-policy equality work without that optional preallocation. It does not
establish root cause, trainability or a permanent fix. A bypass failure stops here.

Budget:600seconds plus30seconds termination grace, no retry/fallback, downloads,
paid APIs, model-copy changes or training. Uses the verified standing small-scale
authorization in paper/AUTHORIZATION_UPDATE_20261113.md. PLAN.json freezes source
and input hashes before execution. Only syntax checks are new CPU validation; the
existing frozen load-only worker is reused. No claim of tested GPU behavior before run.

```bash
python3 bottleneck_diagnostics/warmup_bypass_v1/prepare.py
bash bottleneck_diagnostics/warmup_bypass_v1/launch.sh
```
