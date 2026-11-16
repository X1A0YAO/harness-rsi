# Frozen v6 adapters: 64-query independent evaluation

Authorization: user explicitly approved expanding independent evaluation to64 queries, five controls,
640 Executor query requests plus necessary support, no training, paid API or checkpoint selection.
One attempt only; failure stops without retry. This is a new evaluation budget, not v6 residual quota.

Fixed design: 8 episodes, each with 2 new support questions and 8 new queries. Same H0 feedback
for both saved adapters; masked only removes established parent_final/strict/correct fields.
64 queries total exclude old8 and all historical IDs/reservations and normalized question duplicates.
Selection from pinned GSM8K train uses question-only fixed hash, length<=384 tokens; no reward
or disagreement selection. No pretraining-unseen claim. Dataset/schedule and source hashes freeze
before loading; CPU creates answer sidecars only after selection. REAL query gold inaccessible until
all32 full/masked initial/terminal episode policies sealed. No query feedback to actor.

Primary comparison terminal_full minus initial_full. Secondary terminal_full minus H0,
terminal_full minus terminal_masked, initial_full minus initial_masked. Descriptive unadjusted
secondary intervals, no multiplicity-controlled significance claim. Report paired rescues/regressions,
net/64, exact paired McNemar (item independence assumption explicitly limited), and seed-fixed
episode bootstrap percentile intervals (20000 resamples, 8 clusters). Also report each episode delta;
64 tasks are not64 independent adaptation experiments. New support/query not mixed with old8.
If shared greedy configuration outputs repeat they are charged fresh, checked, never called learning.
No nine-grid counterfactual collection; exact expected policy reward remains unidentified.

One Qwen3-1.7B NF4 double quant/BF16/SDPA base load, original tokenizer revision. Load saved
v6 initial and unique terminal adapter tensor snapshots, verify layout/file/parameter hashes.
Freeze all parameters, no optimizer construction, no checkpoint recomputation, no grad-enabled
forward or backward. Proposer role retains train mode with dropout0 as in v6, no_grad; Executor
eval/all adapters disabled unchanged. Same greedy coldKV inference, EOS suppression and strict
whole-output numeric parser. seed42. Ordered initial/terminal scoring; all selections before query.

Budget:16 support pipelines*2=32 Executor +5*64*2=640 query=672 total. Proposer score32*6=192.
0 backward,0 steps,1 base+tokenizer load. Per request draft512/review64 new tokens,input<=2048;
max generated193536, root forwards193728, fed tokens2801664 (inherited worst-case2048 each
pipeline stage plus decoding and actor score envelopes). 512MiB artifacts including transport.
3hour REAL wall cap,30s max cleanup; v6 rate estimated~125min, allowed180min protects larger
questions without unbounded extension. CPU preparation/report/publication outside model wall clock.
Fresh host commit headroom>=12GiB, existing supervisor running-memory and cleanup rules retained.
Memory roughly v6 plus2 CPU LoRA copies; GPU ~1.5–2GiB observed v6 after loader reset, not guarantee.

Stop: failed CPU/source/layout/tokenizer/role checks, low admission, nonfinite energies/weights,
any backward/step attempt, source adapter mutation, budget/input/token/wall breach or worker error.
No fallback parser, caching for extra experiments, question replacement, rerun or extra seed.
At end base/quant checksum unchanged, loaded adapter unchanged and owned cleanup confirmed.
Preserve every old file; report success/failure and GO/MODIFY/STOP then await user decision.

## v3恢复范围

本次采用已通过实际PEFT依赖CPU检查的FrozenEvaluationRoles，保持v1原64题和16support、预算、顺序和对照不变。用户最新指令先完成64题评价，再仅设计公平对照；该指令用于本次新尝试授权。v1已失败结束，v2仅CPU，均不覆盖。0更新，失败停止。
