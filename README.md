# Harness RSI — Executor 冻结前提下的组件级反事实归因 + credit-informed proposer 训练

> Repository layout: this branch carries the **Harness RSI** project only.
> The earlier `weight-space-rsi` project lives in a separate repo
> (X1A0YAO/recursive-self-improvement) and is NOT part of this history.
> History was rewritten to exclude it (filter-repo, phase-0 sync).

## Status: Phase 0 complete — Gate A pending adjudication (2/3)

- Literature side: 19+ papers first-hand verified (`harness-rsi-survey/`)
- Theory: 4 math fixes (`THEORY_APPENDIX.md`) — stratified CATE, reward
  decorrelation proof (Prop 2), segment-level double-baseline advantage,
  2^(5-1)_V factorial + TOST
- Synthetic Monte Carlo: preregistered (`prereg_sim.md` committed before any
  run), 0$ cost, all deviations disclosed (`OBJECTIONS.md`)
- Budget: closed at MVP $10-30 [est] (`BUDGET_AND_SURFACE.md`)

## Key docs

| File | Content |
|---|---|
| `REVIEW_RESPONSE.md` | Phase-0 receipt, per-item status, Gate A self-assessment |
| `THEORY_APPENDIX.md` | T1.1-T1.4 math corrections with propositions & proofs |
| `BUDGET_AND_SURFACE.md` | Budget closure table, 5-component re-cut, OOD plan |
| `OBJECTIONS.md` | 3 deviation disclosures + 2 substantive objections + 1 pending decision |
| `prereg_sim.md` | Frozen simulation preregistration (committed pre-run) |
| `sim/`, `sim_results/` | Reproducible Monte Carlo + raw outputs + figures |
| `harness-rsi-survey/` | LITERATURE_REVIEW / NOVELTY_ANALYSIS / MATRIX / ALGORITHM / EXPERIMENT_PLAN / RECOMMENDATION + 25 evidence notes |

## GitHub sync channel

Direct `git push` (443) is blocked from this machine; sync goes through
`gh api` (tarball upload). Run `sync/verify_remote.ps1` after any sync.
