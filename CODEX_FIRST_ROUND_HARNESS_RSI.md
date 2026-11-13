# Codex Task: Harness-RSI Round-1 Feasibility Pilot (RTX 4060 / 8GB)

> **Executor-facing task specification.** Execute only this narrowly scoped first-round pilot. Do **not** expand into the ACL-scale experiment, real SWE-bench execution, API calls, or a new algorithm until the user reviews the measured results.

## 0. Task ownership, files, and stop conditions

- The human researcher owns the project; this Codex run is authorized to inspect, install project-local dependencies, debug the supplied pilot, execute **local** training, and produce an evidence-backed report within the chosen experiment directory.
- **Input file:** `harness_rsi_4060_smoke.py` (supplied separately alongside this task file). If missing, **stop and ask for it**. Do not download code from arbitrary URLs or silently substitute an unrelated implementation.
- **Optional background:** `HARNESS_RSI_ACL_RL_EXPERIMENT_PLAN.md`. This is research context only, not permission to launch later-phase experiments.
- Work in the current project directory (or a named `harness-rsi-round1/` subdirectory if there is no project). Preserve existing user files. Do not overwrite earlier runs; use distinct output directories.
- **No GLM/OpenAI/other paid API calls.** Do not read, copy, print, or transmit secrets. This is an offline **synthetic Executor** test. Do not use the lab GLM Coding Plan proxy.
- **No large model downloads until confirming actual VRAM, free disk space, Python/CUDA compatibility, and the user's environment.** If GPU drivers or administrative system changes are required, explain the blocker and ask instead of changing system configuration without approval.
- Use the single RTX 4060, expected 8GB VRAM. If actually RTX 4060 Ti 16GB, note it but retain the same model for fair results.
- If an experiment errors repeatedly, record full traceback and stop after one bounded diagnosis/fix attempt. No unbounded retries or unattended overnight runs.

## 1. Research question and claim boundaries

**Question for this round:** Can one small, locally trainable Proposer implement two independently sampled component edits, train by both outcome-only group-normalized REINFORCE and sparse component leave-one-out policy gradient (S-CLOO-PG), and produce trustworthy, comparable telemetry on RTX 4060 8GB?

This round does **not** test the final ACL hypothesis on real coding agents. The supplied simulator has only four possible `(x,y)` contexts; its repeated evaluation episodes are **in-distribution checks, not OOD generalization**. Do not market the outcome-only trainer as a full TRL GRPO/PPO implementation: it is a **GRPO-style, group-normalized REINFORCE baseline** with one parameter update per group and no PPO clipping.

## 2. Frozen initial decisions

| Field | Value |
|---|---|
| Proposer | `Qwen/Qwen3-1.7B` |
| Executor / reward | Deterministic synthetic `reward()` in the supplied Python file |
| Local training | 4-bit NF4 QLoRA, double quant, BF16, attention SDPA |
| LoRA | rank=8, alpha=16, dropout=0.0; target `q_proj`, `v_proj` |
| RL optimizer | AdamW, learning_rate=1e-5, grad clip=1.0 |
| Actions | Two components, each independently sampled as one binary action; `None` is component deletion |
| Group size | `G=4` |
| S-CLOO | One uniformly random deleted component per bundle, propensity `p=1/2`, weight `1/p=2` |
| Seeds | Start 42; only after success add 43 and 44 |
| Generation | No vLLM; Qwen3 thinking mode disabled; restricted 0/1 single-token pilot action space |

Do not switch to a 4B/7B model, vLLM, arbitrary patch generation, or a real Executor during this pilot. If 1.7B is genuinely OOM after bounded memory fixes, run a minimal **diagnostic** using `Qwen/Qwen3-0.6B`, mark the model change conspicuously, and do not claim it is a controlled comparison against 1.7B.

## 3. Stage A — environment and deterministic checks

1. Inspect OS, GPU and current processes with `nvidia-smi`, and record card, **total/free VRAM**, driver, CUDA runtime, OS, Python, torch, transformers, peft, accelerate and bitsandbytes versions. On Windows, prefer an already-working WSL2 Linux environment; ask before installing or reconfiguring WSL/drivers.
2. Create/use a project-local virtual environment. Use an appropriate official PyTorch CUDA build if the existing torch does not detect CUDA. Install the minimal dependencies only; do not install vLLM or TRL for this custom-script smoke test.
3. Check syntax: `python -m py_compile harness_rsi_4060_smoke.py`.
4. Check pure-Python estimator identity: `python harness_rsi_4060_smoke.py --self-test`. **Gate A:** must print `PASS`.
5. Read the script and confirm both components' edit actions depend on the same state and component, **not each other's sampled edit**. Verify `None` deletion does not collapse into valid edit `0`.
6. Validate `"0"` and `"1"` are each single tokens under the selected Qwen tokenizer; if not, stop and propose a minimal, recorded alternative.

## 4. Stage B — one-seed GPU smoke run

Use `--seed 42`, group=4, and only four optimizer updates per arm, with distinct output directories:

```bash
python harness_rsi_4060_smoke.py --method outcome --steps 4 --group-size 4 --seed 42 --output runs/seed42/outcome_smoke
python harness_rsi_4060_smoke.py --method scloo   --steps 4 --group-size 4 --seed 42 --output runs/seed42/scloo_smoke
```

**Gate B:** both must finish; `summary.json`, `metrics.jsonl`, and saved LoRA adapters must exist; no NaN/Inf; CUDA is actually used, not silent CPU fallback; peak VRAM is recorded. Count expected **synthetic evaluator conditions**, excluding evaluation-for-monitoring: outcome=16; S-CLOO=32. If OOM: clear extraneous GPU processes **only if they belong to this run**, make exactly one documented attempt to reduce memory pressure, otherwise stop with diagnostics and the suggested 0.6B fallback. Do not terminate unrelated processes.

## 5. Stage C — first actual pilot, contingent on Gate B

Run these three arms from identical starting pretrained weights, with the same seed and recorded code/dependencies. Do not warm-start one arm from another arm's adapter.

```bash
python harness_rsi_4060_smoke.py --method outcome --steps 24 --group-size 4 --seed 42 --output runs/seed42/outcome_24
python harness_rsi_4060_smoke.py --method scloo   --steps 24 --group-size 4 --seed 42 --output runs/seed42/scloo_24
python harness_rsi_4060_smoke.py --method outcome --steps 48 --group-size 4 --seed 42 --output runs/seed42/outcome_48_budget_matched
```

The 24-step methods compare **equal optimizer updates but unequal evaluator spend**. The S-CLOO-24 / outcome-48 pair compares **equal synthetic evaluator condition count (192)** but has unequal optimizer steps. Report both caveats; also report GPU training time so that the latter is not incorrectly called fully compute-matched.

If all three succeed and runtime/VRAM look reasonable, repeat **Stage C only** with seeds 43 and 44 (replace seed and output path). This is a 3-seed feasibility pilot, **not** an ACL-power statistical study. If it is prohibitively slow, finish seed 42, provide actual timings and stop; do not extend the budget on your own.

## 6. Check correctness and fair logging

- Confirm task-state sampling uses an RNG independent of sparse deletion-index sampling so matching seeds do not accidentally alter the state sequence solely due to S-CLOO random-number consumption.
- Confirm one fresh bundle gets exactly one deletion in S-CLOO, with propensity 0.5 and multiplier 2, and that the sampled component's log-prob is the **only** log-prob multiplied by that component-specific advantage.
- Confirm outcome-only acts on the joint two-component log-prob with a group-normalized outcome advantage.
- Compare logs at **actual cumulative evaluator conditions**, not just update number. The simulator's `executor_conditions` are evaluation-function invocations and **not API token cost**.
- Log model ID/revision (if available), seed, dependencies, GPU model/VRAM, peak allocated/reserved VRAM, wall-clock time, initial/final evaluation reward, training-reward trajectory, number of updates and evaluator conditions, and any warnings.
- Preserve raw per-run `metrics.jsonl` and `summary.json`. Do not selectively omit failed seeds.
- If reward is saturated at initialization or the small environment yields zero-variance groups, report this as a **task-design limitation**; do not silently modify the reward after looking at results.
- Always explicitly label the simulated environment's 4 repeated contexts as a **smoke test**. It cannot support claims about real Harness optimization, cross-task transfer, or S-CLOO superiority.

## 7. Deliverables

Write these artifacts under `round1_results/` (do not overwrite preexisting results):

1. `REPORT.md` — concise, evidence-based, including:
   - exact hardware, CUDA and Python package versions;
   - executed commands, any code edits, and gate outcomes;
   - table with method, seed, update count, initial/final reward, evaluator conditions, wall time, GPU peak memory;
   - comparison of same-step vs same-evaluator-count results;
   - interpretation limited to the toy pilot;
   - **GO / MODIFY / STOP** recommendation with clear reason.
2. `RUN_COMMANDS.md` — exact reproducible commands and environment setup, without any credentials.
3. `DEPENDENCIES.txt` — dependency versions (for example `pip freeze`, redacted if necessary).
4. `FAILURES.md` — any blockers/tracebacks if stages fail; avoid fabricating outputs.
5. Existing raw `runs/` directories with JSONL/JSON and adapter weights; list paths in `REPORT.md`. Leave model adapters local unless the user explicitly requests remote upload.

**Final Codex response to human:** report precisely what ran, what did not run, and the local path to `round1_results/REPORT.md`; ask for user approval before real GLM API evaluation or an ACL-scale experiment.

## 8. Mathematical audit (necessary before trusting the outcome)

For selected component `j`, sparse credit is

\[
\widehat A_j = \frac{R(B)-R(B\setminus\{e_j\})}{P(J=j)} = 2\,[R(B)-R(B\setminus\{e_j\})] .
\]

This is used with `log pi(e_j | state, component_j)` **only**. On the synthetic bandit, direct enumeration plus finite differences should reproduce the policy-gradient identity. This baseline is conditionally valid **because the two edits are sampled independently**. Do not transfer that theoretical conclusion to autoregressively generated bundles or to a clipped PPO objective without a separate derivation.

---

**Budget gate:** Do not run Stage C until Stage A and B pass. Do not run a real Executor, consume paid API quota, or expand the task list without explicit permission.
