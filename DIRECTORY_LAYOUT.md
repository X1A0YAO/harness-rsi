# Harness-RSI directory relocation

Completed on 2026-11-13 after all training, plotting, reporting and audits stopped.

```text
D:\Proj\
  harness-rsi\       # this Harness project, including its Git metadata
  weight-space-rsi\  # separate project and repository; not moved or edited
```

The former `D:\Proj\harness-rsi-survey` is now `D:\Proj\harness-rsi`.
The WSL prefix changed from `/mnt/d/Proj/harness-rsi-survey` to `/mnt/d/Proj/harness-rsi`.
All files below the old project directory retain their relative paths and contents.
Historical commands, logs, metadata and reports retain their original absolute paths;
they were not rewritten to make past executions appear to have used the new location.

Harness-related files formerly scattered directly under `D:\Proj` were moved as follows:

| Old root item | New location below `harness-rsi/` |
|---|---|
| `.git/` | `.git/` |
| `sim/`, `sim_results/`, `sync/` | same relative names |
| `BUDGET_AND_SURFACE.md`, `THEORY_APPENDIX.md`, `OBJECTIONS.md`, `REVIEW_RESPONSE.md`, `prereg_sim.md` | same filenames |
| root `harness_rsi_4060_smoke.py` (unedited original) | `legacy_root/harness_rsi_4060_smoke.original.py` |
| root `README.md` | `legacy_root/README_PHASE0.md` |
| root `.gitignore` | `legacy_root/.gitignore` |
| `_remote-snapshot/` | `legacy_root/_remote-snapshot/` |

The instrumented training entry point `harness_rsi_4060_smoke.py` already in the project
was preserved; it was not overwritten by the older root-level copy.

Git HEAD and index bytes are unchanged. No files were staged, committed, reset or pushed.
Because the old project subdirectory is now the repository root, Git may display
uncommitted directory-reorganization differences against the older tracked layout.
These are working-tree changes, not a history rewrite. Existing changes in `sync/`
were preserved. Remote synchronization was not performed in this side conversation.

Only generated virtualenv launchers/activation files and `pyvenv.cfg` strings referencing
the old prefix were repaired (36 files); no dependency upgrades or training code changes
were made. Direct Python startup and installed versions were checked at the new paths.

Current local usage:

```bash
cd /mnt/d/Proj/harness-rsi
.venv-round1/bin/python --version
```

Old launch scripts and exact executed commands are historical records. Use their
recorded commands with the prefix mapping above when preparing a separately authorized
future run; do not rerun an existing output directory or its training driver.

Evidence is in `round2_ppo_kl_pilot/side_verification_20261113/`:

- `MIGRATION.json`: every root item moved, Git snapshots and environment path repairs.
- `MIGRATION_ASSETS_BEFORE.json` / `MIGRATION_ASSETS_AFTER.json`: 514 frozen research files
  compared before and after the move, including cached model snapshot files.
- `audit_final.json`: independent CPU reconstruction of all 20 complete runs.

The `.venv-round1/`, model cache and local adapter directories remain on this machine.
