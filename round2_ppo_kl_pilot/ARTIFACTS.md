# Pilot handoff

Read COMPARISON.md for reviewed conclusions, paired tables, failures, limitations and figures.
Recommendation: **MODIFY; wait for human review.** No next training round was started.

| Artifact | Contents |
|---|---|
| METHOD.md | Frozen formulas, controls, pre-GPU gates and budget rules |
| RUN_COMMANDS.md | Actual old-path commands, versions, offline settings, recovery and plotting |
| ../harness_rsi_ppo_kl_pilot.py | Separate new training entry point; original round-1 entry point unchanged |
| unit_tests.json / GPU_GATE.json / SEED42_GATE.json | Correctness and resource gates |
| all_runs_manifest.json | 2 smoke + 18 main completed runs |
| runs/seed42, seed43, seed44 | Per-arm configs, rollouts, fixed old logp/credits, epochs, curves, summaries, local adapters |
| results.csv / paired_effects.json | Exact final J, budget AUC, confidence and paired contrasts |
| initial_state_probabilities.csv / final_state_probabilities.csv | All four states, two components, correct probabilities and entropy |
| telemetry_summary.csv/json | Advantage, gradient norms, zero-credit groups and transient confidence extremes |
| action_counts_by_epoch.csv | Explicit action/deletion counts and condition accounting |
| learning_curves.png/svg | J and frozen-reference KL vs actual evaluator conditions |
| confidence_curves.png/svg | Wrong-confidence mass and entropy vs actual conditions |
| J_vs_optimizer_updates.png/svg | Equal-update descriptive plot |
| AUDIT.json / adapter_inventory.json | Independent loss/KL/cache/J/count audit and 40 adapter-file SHA256 records |
| preservation_before.json / preservation_after.json | Original 235 files verified unchanged |
| side_verification_20261113/audit_final.json | Separate CPU recomputation of all 20 completed runs |
| driver.log / FAILURE_TRACEBACK.log / driver.exit_code | Original OOM and exit 1 preserved |
| RECOVERY_PLAN.json / recover_seed44.py / recovery_seed44.log | One bounded fresh-process seed44 recovery |
| recovery_launcher_observed.txt / RECOVERY_STATUS.json | Blank Python exit record and wrapper failure disclosed, artifact completion independently checked |
| PLOTTING_DEPENDENCIES.txt / plotting_setup.log | Separate plotting environment, training dependencies untouched |

Budgets: main 1728 optimizer updates and 2880 training evaluator conditions; with smoke 1744 / 2912.
No paid APIs, new large models, real Harness execution or hyperparameter changes.
Original failed-driver manifest and the separate seed44 recovery manifest remain intact.
Adapters are local and excluded from ordinary Git commits; inventory hashes accompany the report.
Plots have been visually reviewed. Only the preregistered seven-checkpoint AUC is the primary metric;
any dense-group AUC in the side audit is an exploratory sampling-sensitivity calculation.

The final user-selected project directory is D:/Proj/harness-rsi, formerly D:/Proj/harness-rsi-survey.
Organization is performed only after this handoff. Historical paths in raw logs/commands are retained;
use the coordinating chat's relocation record for the old-to-new mapping. Existing output directories
are deliberately rejected by training entry points, rather than silently overwritten on rerun.
