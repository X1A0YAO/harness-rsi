# Resource-gated original-loader verification v1

Prepared only; no GPU execution in this implementation turn. The host-resource
choice remains pending. This protocol does not change Windows settings, close
applications, restart Windows/WSL, or restore positive-control training.

Purpose: after host commit resources improve, determine whether the original,
unchanged Qwen3-1.7B NF4/BF16 loader and initial eight state/component policy
queries work. This is one new, explicitly bounded diagnostic under the recorded
small-scale authorization, not reuse of a spent approval or retry of an old run.

Limits: at most one model load, eight no-grad policy forward pairs, sixteen toy
monitor reward enumerations, zero backward/optimizer updates, paid APIs or new
cache copies. Use the existing native ext4 snapshot and original allocator setting
expandable_segments=True. No warmup bypass, dependency edits or model-size change.

Before launch: verify source hashes; read Windows commit counters. Require at least
12 GiB headroom. An unavailable/invalid reading fails closed. The worker also
verifies all nine native file hashes and frozen package versions before loading.
The same helper retains the four-bit/CUDA/action-ID/initial-J assertions.

During the worker: sample host counters approximately every five seconds, with a
ten-second maximum query timeout and a shared 600-second overall deadline. Stop
if remaining headroom falls below 2 GiB, counters become unavailable, the worker
fails, or time expires. These thresholds are conservative engineering choices,
not measured model requirements. Sampling is not an instantaneous memory cap;
pressure can rise between polls. Preserve all observations and errors.

Termination targets only the new POSIX process group created for this worker.
Send TERM, wait at most five seconds, then KILL if the owned group remains; wait
at most five more seconds. Parent interruption also cleans up that owned group.
The Linux child registers PR_SET_PDEATHSIG=SIGKILL before exec and checks its
parent PID, so an abrupt parent death also kills the direct Python load worker.
This guard is CPU-tested; it does not claim to kill arbitrary independently
detached descendants (none are launched by this loader). See the
[Linux API description](https://man7.org/linux/man-pages/man2/PR_SET_PDEATHSIG.2const.html).
An external timeout is 610 seconds plus at most 20 seconds forced-stop grace.
No unrelated process, application, WSL distribution or GPU job is terminated.

Outputs are exclusive-create. The execution directory cannot be reused, even
after admission denial or a native fatal signal. The default command is a read-only
preflight; model execution requires explicit `--execute` and is never triggered
by preflight completion. CPU validation uses tiny Python sleep/exit workers only,
not Torch or a GPU. No training arm can be selected through this wrapper.

```bash
# Read-only, no model or GPU allocation:
python3 bottleneck_diagnostics/resource_load_v1/controller.py --preflight
# Not run during preparation; only after a fresh passing preflight:
bash bottleneck_diagnostics/resource_load_v1/launch.sh
```

Success means the single original load and initial policy match passed. It does
not prove backward/optimizer viability, host resources as the sole prior cause,
or any credit method's learning advantage. Resource and restart/load changes are
potential confounders. Failure stops this attempt; no automatic method alteration,
second load, training, or enlargement follows. After a real run, additionally
collect Windows event2004 records for its time window and audit terminal status.
