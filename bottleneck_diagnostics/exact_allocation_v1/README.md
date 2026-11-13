# Exact first-allocation contrast

This finite diagnostic was preregistered in PLAN.json after the instrumented model
load exposed the exact request:860287488float16elements,1720574976bytes.
It used two fresh processes (expandable_segments False/True), one request each as
the first explicit test tensor, followed by zero-write, synchronize, endpoint check
and release. No model loading or training. Both processes passed.

See [the joint report and audit](../warmup_trace_v1/REPORT.md). Original files remain
immutable. CPU preparation checked syntax and exact extraction of the recorded
request; it was not a GPU validation. Authorization was the verified standing
small-scale grant recorded in paper/AUTHORIZATION_UPDATE_20261113.md.

Commands executed once:

```bash
python3 bottleneck_diagnostics/exact_allocation_v1/prepare.py
bash bottleneck_diagnostics/exact_allocation_v1/launch.sh
```
