# Exact commands and environment

Project: `D:/Proj/harness-rsi-survey`, WSL2 Ubuntu path `/mnt/d/Proj/harness-rsi-survey`.
Training uses existing `.venv-round1/bin/python` (Python 3.10.22), Torch 2.9.1+cu128 / CUDA12.8,
transformers4.57.1, peft0.17.1, accelerate1.11.0, bitsandbytes0.48.2. No training dependency upgrades.
GPU NVIDIA RTX4060 Ti 8188MiB, Windows driver621.14. Selected metadata recorded in environment.json;
the round-1 full dependency lock remains at `../round1_results/DEPENDENCIES.txt`.

Executed setup/gates:

```bash
cd /mnt/d/Proj/harness-rsi-survey
python3 -m py_compile harness_rsi_ppo_kl_pilot.py
.venv-round1/bin/python harness_rsi_ppo_kl_pilot.py --self-test > round2_ppo_kl_pilot/unit_tests_output.log 2>&1
# The JSON part of the stdout above is stored unchanged as unit_tests.json (original self-test also prints PASS).
python3 round2_ppo_kl_pilot/preserve_inputs.py before
bash round2_ppo_kl_pilot/launch.sh
```

`launch.sh` runs `timeout 10800 .venv-round1/bin/python -u harness_rsi_ppo_kl_pilot.py`, saves
driver.log and driver.exit_code, and never overwrites them. The driver runs S0/S3 two-group smoke
before six 24-group arms for seed42; seeds43/44 are conditional on SEED42_GATE.json.
All parameters, arm ordering, stream seeds, state schedule and resource thresholds are fixed in METHOD.md.
No CLI override permits tuning epochs, epsilon, beta, learning rate, or model size.

Offline cache/environment are set inside the new entry point BEFORE importing Torch/Transformers:
HF_HOME points to the original local cache, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1,
HF_HUB_DISABLE_IMPLICIT_TOKEN=1, HF_HUB_DISABLE_TELEMETRY=1,
CUBLAS_WORKSPACE_CONFIG=:4096:8. No model or reference-model downloads occur.

After the driver finishes (no further training):

```bash
python3 round2_ppo_kl_pilot/preserve_inputs.py after
# Analysis/Matplotlib run in a separate plotting environment; commands and actual plotting
# dependency versions are recorded in plotting_setup.log and PLOTTING_DEPENDENCIES.txt.
bash round2_ppo_kl_pilot/setup_plotting.sh > round2_ppo_kl_pilot/plotting_setup.log 2>&1
round2_ppo_kl_pilot/.venv-plots/bin/python round2_ppo_kl_pilot/analyze.py
python3 round2_ppo_kl_pilot/summarize_telemetry.py
```

The successful final analysis stdout is saved in analysis.log and telemetry_analysis.log.
REVIEWED_FINDINGS.md supplies the reviewed interpretation inserted by analyze.py into
COMPARISON.md, while all numeric tables and figures are regenerated directly from saved logs.
The original training environment is unchanged. Matplotlib 3.10.7 and its frozen dependencies
are isolated in .venv-plots; setup_plotting.sh disables Python-runtime downloads and installs
only public plotting packages from PyPI.

Training artifacts are in `runs/seedXX/ARM_main/` and `ARM_smoke/` under this NEW pilot directory.
Each arm restores exact initial LoRA tensors and starts a fresh AdamW optimizer; the immutable
pretrained base is reused within a seed, then freshly loaded for the next seed. No trained adapter
is used as another arm's start. Existing round-1 files are only read and hash-checked.
Final adapters are local; no external service or real Harness Executor is invoked.

## One bounded seed44 recovery

The original driver completed 2 smoke + 12 main runs (seeds42/43), then failed while loading
seed44 (`prepare_model_for_kbit_training`, FP32 conversion, CUDA OOM). It did not start seed44
optimizer updates. Original driver.log / FAILURE_TRACEBACK.log / driver.exit_code / run_manifest.json
are preserved, including exit code 1.

Executed once in a new process, without rerunning any completed arm:

```bash
timeout 5400 .venv-round1/bin/python -u round2_ppo_kl_pilot/recover_seed44.py > round2_ppo_kl_pilot/recovery_seed44.log 2>&1
```

The recovery sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before importing Torch.
All model/reward/optimization settings remain identical; reference_cache.json is read and its
tensor hash rechecked. Its separate recovery_manifest_seed44.json and recovery exit code preserve
the original failed-driver evidence. A second OOM stops work, with no further training attempt.

Observed completion: all six seed44 summaries/adapters and the final RECOVERY COMPLETE marker
were saved. However, the one-off WSL shell wrapper failed to preserve the Python exit status:
its exit-code file contains only a newline, and the wrapper itself returned 1 with
`bash: line 1: exit: : numeric argument required`. The exact Python process exit code is
unavailable; no zero is fabricated and no training is repeated. See recovery_launcher_observed.txt
and the independent complete-artifact audits. The allocator emitted a deprecation warning
recommending PYTORCH_ALLOC_CONF; the actual setting used was the older spelling shown above.

## Requested directory organization

During computation the project stays at D:/Proj/harness-rsi-survey. The user confirmed in the
authorized coordinating chat that final project location should be D:/Proj/harness-rsi.
The side chat owns directory/Git organization and waits until all training, plotting and reporting
finish. Historical old-path commands are retained, not rewritten to impersonate execution at the
new path. After relocation, use the recorded old-to-new mapping for file lookup.
