# Controlled stage-cache cost audit — no real Executor

Question: do phase-aware whole-episode keys overcharge identical factual/CF
requests, and how does the draft->review dependency graph change marginal cost?
No reward, verifier, Proposer/Executor model, GPU, API or training is run. The
backend returns deterministic hashes of its full request. This validates a cost
contract, not real acceleration, output quality, credit variance or learning.

Fixed factorial design:4 groups of G=4 proposals (all distinct, all no-op, repeated,
mixed);2 nonce designs (shared fixed nonce versus separate paired nonce per parent);
4 cache policies (none, old phase-aware episode, phase-independent semantic episode,
semantic stage);2 conditions (cold, common parent prewarm charged to every method).
For each cell run Outcome and Full once, plus all16 independent uniform Sparse
component-choice patterns. Total1152 trials,<=36,864 mock backend calls,<=18,432
logical episodes. Fresh cache per trial; same request/outcome list must match the
predeclared no-cache counterpart. No Monte Carlo or selected case extension.

Stage semantics: draft uses task + draft_instruction; review uses task + frozen
draft response + review_instruction. Full deletion restores a parent's slot. A
review-slot counterfactual can reuse the factual draft at the SAME nonce. Shared
parent drafts across different parent bundles are reusable only if their full
request/nonce matches. Never omit seed/nonce, tokenizer, Executor revision/adapter,
decode policy, task/split/content or workflow from appropriate keys.

Check access against the existing frozen actual task-ID registry BEFORE lookup;
omitting usage phase from semantic identity must not bypass permissions. Task
text is a labelled handwritten fixture, not an actual benchmark answer. Stage
caches hold raw generated strings, never scores or checker judgments. Whole-
episode keys retain a checker revision for conservative outcome compatibility.

Main cold, distinct hypotheses (count units, not timing): naive O/F/S=8/24/16.
Per-parent paired nonces + stage reuse gives8/20/14. Shared nonce + group reuse
gives8/17/12.9375 expectedSparse (exact16-pattern mean). Validate formulas rather
than assert a policy must win. No-op/repeated/warm counts are reported without
selecting favorable cases. Both logical requests and actual mock call misses
stay visible; prewarm is not free. Historical toy budgets are not rewritten.

One stdlib test process<=70seconds plus10seconds cleanup, explicit fixture data
<=64MiB, artifacts<=32MiB; no network, old source edits or dependency install.
Exclusive outputs, no retry. Stop on identity/access, outcome-equivalence,
count/formula or resource/time failure; retain partial traces. Start before08:00,
night GPU allowance remains0 and cumulative artifact cap2GiB applies.
