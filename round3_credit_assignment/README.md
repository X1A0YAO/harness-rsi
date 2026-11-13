# Round3 credit-assignment handoff

Recommendation: **MODIFY**. Training stopped after interruption; only seed42 is complete.
No paid API, external Harness run, model expansion, extra arm or hyperparameter tuning.

- GRADIENT_ORACLE_REPORT.md: exact gradient/covariance/bias/MSE/cosine and840000 MC checks.
- LEARNING_COMPARISON.md: seed42 five arms, equal updates/budgets/time and paired AUC.
- RESEARCH_CONCLUSION.md: supported logit-variance mechanism, unsupported budget-learning advantage, limits.
- METHOD_AND_LIMITATIONS.md and RUN_COMMANDS.md: frozen protocol and actual commands/dependencies.
- gradient_exact.json / gradient_mc.json / policy_points.json: all exact matrices, MC errors and historical cache/adapter hashes.
- learning_results.csv / state_probabilities.csv / paired_results.json / common_interval_auc.json: complete-run numerical results.
- AUDIT.json: one combined audit with interruption disclosure; adapter_inventory.json: local model artifact hashes.
- INTERRUPTION_STATUS.json: seed43 partial46steps, unknown exit code, seed44 not started; no reruns.
- runs/: immutable complete/partial raw logs, configs, checkpoint curves and local complete-run adapters.
- history_before.json / history_after.json:774 historical files preserved unchanged; newly added source is separate.
- CODE_AND_DEPENDENCY_HASHES.json: exact current implementation and dependency snapshot hashes.
- gradient_quality.png/svg, equal_updates.png/svg, equal_budget.png/svg: scientific figures, visually reviewed.

Completed3smoke+5main:372updates and2400 training conditions. Partial seed43 adds46observed updates/184conditions,
so total observed418/2584. Partial data are not passed off as a completed comparison. Monitor reward enumerations
are separate from the preregistered training-condition budget. No model cache or adapter is uploaded.

Resume and rerun are deliberately not automatic: output directories reject overwrite; incomplete run has no
optimizer checkpoint for a true continuation. Any further training requires researcher approval of a new scope.
