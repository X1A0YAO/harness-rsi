# Executed commands and reproducibility

Windows project D:/Proj/harness-rsi; WSL Ubuntu /mnt/d/Proj/harness-rsi. No path relocation this round.

```bash
cd /mnt/d/Proj/harness-rsi
python3 round3_credit_assignment/preserve_history.py before
round2_ppo_kl_pilot/.venv-plots/bin/python round3_credit_assignment/gradient_oracle.py > round3_credit_assignment/stage_a.log 2>&1
python3 -m py_compile harness_rsi_round3_credit.py round3_credit_assignment/estimators.py
bash round3_credit_assignment/launch.sh
# After all GPU processes have ended:
python3 round3_credit_assignment/preserve_history.py after
round2_ppo_kl_pilot/.venv-plots/bin/python round3_credit_assignment/analyze_learning.py > round3_credit_assignment/analysis.log 2>&1
```

launch.sh is a file-based Bash wrapper, preserving each true exit code (avoids the prior inline shell status interpolation problem).
One fresh process per seed; timeout5400seconds each, halt on any failure. Seed42 gate precedes all further seeds.
No retries or overwritten output directories. Offline flags and expandable_segments allocator are set before importing Torch.

Training environment reused unchanged: Python3.10.22, Torch2.9.1+cu128, CUDA12.8, Transformers4.57.1,
PEFT0.17.1, Accelerate1.11.0, bitsandbytes0.48.2; NVIDIA RTX4060Ti8188MiB, driver621.14.
Plotting reuses the existing isolated round2 environment with NumPy2.2.6 / Matplotlib3.10.7.
There was no dependency install/update. Initial attempt to snapshot via python -m pip failed because pip
is not installed in the uv-managed training env; snapshots were then obtained successfully using:

```bash
/home/lxy/.local/bin/uv pip freeze --python .venv-round1/bin/python > round3_credit_assignment/TRAINING_DEPENDENCIES.txt
/home/lxy/.local/bin/uv pip freeze --python round2_ppo_kl_pilot/.venv-plots/bin/python > round3_credit_assignment/PLOTTING_DEPENDENCIES.txt
```

Source/dependency hashes, per-seed GPU metadata, cache/adapter provenance and historical asset hashes
are saved. Model revision and all hyperparameters are fixed in METHOD_AND_LIMITATIONS.md.
No paid API, model downloads, external service, free-form patches or real Harness runs.

Cost accounting follows the task's **training evaluator** definition (4/8/12 per O/S/F group).
Exact monitor checkpoints enumerate16 reward outcomes each (four states times four bundles), separately
from training costs. They use deterministic CPU toy reward calls, not API evaluations; report their
count separately rather than adding them to the prescribed192/384/576 training-budget labels.
Stage A enumeration/MC and final CPU audits also call the cheap reward and are not training budgets.

## Actual interruption and final handoff

The launch stopped during the human interruption: seed42 exit_code=0, all8runs complete;
seed43 O48 stopped after46steps, with no final checkpoint/summary/exit_code; seed44 not started.
Read-only process check found no live round3 training or launch process. No GPU rerun was attempted.
The final CPU report sequence actually used after verifying this state was:

```bash
bash round3_credit_assignment/finish_analysis.sh
bash round3_credit_assignment/final_report.sh
```

final_report.sh records partial-run accounting and explicitly derives the8D uniform aggregate
bias/MSE from saved exact moments; it does not rerun Monte Carlo or train. Subsequent CPU analysis
uses the existing plotting Python3.10 environment. An interim audit in system Python3.12 exposed
1e-16 summation-rounding differences; numeric coefficient checks use1e-12 tolerance.
Windows sandbox access to WSL required approved escalation after resumption; no dependencies
or system policies were changed. All training inputs and sources remain unchanged.
