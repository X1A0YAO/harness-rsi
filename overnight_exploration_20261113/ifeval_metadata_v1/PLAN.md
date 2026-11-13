# IFEval metadata and split feasibility — offline preparation only

One bounded source/metadata audit, not a model or real-Harness experiment. Resolve
the official google-research/google-research master commit once, then retrieve up
to8files at that immutable commit (README, requirements, registry, instructions,
instructions_util, evaluation_lib, input_data.jsonl, LICENSE). At most10network
requests including one connector branch lookup and one read-only Git revision
lookup (the connector did not return SHA);<=10MiB source-file bytes,60seconds per
file,600seconds whole acquisition plus10seconds termination. No request retries,
dependency installation, source-module execution, model/API inference or GPU.

Hash all bytes and retain upstream identity/attribution. Parse JSON/AST using
stdlib only. Validate keys, prompt/ID/kwargs shapes, uniqueness/conflicts, instruction
registry coverage, counts of missing/null arguments and family overlap. Do not
claim verifier correctness from parsing source.

Pre-score eligibility rule: exclude a task if its prompt contains http(s)/www URL
or it explicitly requires "at least" >200words. All reasons/IDs are retained. This
is a resource-feasibility subset, not the official full benchmark. Unrecognized
word-count relation/argument types stop candidate selection, not silently coerce.

Group potential duplicate prompts by NFKC/casefold/whitespace normalization; use
the union of a group's families when holding out a family. Duplicate groups with
different checker metadata are flagged and excluded from candidate allocation;
this flags ambiguity, not a proven contradiction between annotations. Candidate splits need
128 eligible non-OOD groups (pilot16/train64/dev16/IIDquery32) and48OOD groups
(support16/query32). Evaluate all families' availability. If several satisfy these
counts, choose the lexicographically first family; order groups by SHA256 of
`harness-rsi-ifeval-metadata-v1|` + normalized prompt. The choice never uses model
outputs, verifier outcomes or learned performance. Record unused groups too.

Family holdout means that named family is absent from RL train/pilot/dev/IID;
OOD tasks can also contain other familiar families. It does NOT mean all families
on both sides are disjoint. Separately report the family co-occurrence graph and
its connected components to expose stricter isolation limitations.

Analysis: one run<=180seconds plus10seconds termination, explicit data<=64MiB and
artifacts<=20MiB. Exclusive outputs, no retries, no old files overwritten. Missing
capacity is a scientific feasibility result, not an invitation to lower counts
or change filters. No mandatory successful candidate split. Any JSON/schema/hash
failure stops. Candidate IDs do not authorize training, replace final preregistration,
prove verifier validity, or remove public-benchmark pretraining contamination.
