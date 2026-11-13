# GSM8K semantic-answer candidate: bounded offline audit

Purpose: address the task-utility gap before a real Harness pilot. Numeric
ground-truth answers offer a content check beyond IFEval's formal constraints,
but cannot verify rationales, tool use, novel reasoning or broad Harness transfer.
Do not replace historical rewards, task IDs, reports or frozen protocols.

Source: official openai/grade-school-math, master resolved via GitHub branch GET
to immutable commit3101c7d5072418e28b9008a6636bde82a006892c. Read README/dataset.py/
LICENSE through the connector first; the data files need a bounded file download.
Exactly five source downloads:README.md,LICENSE,grade_school_math/dataset.py,
grade_school_math/data/train.jsonl and test.jsonl. Total<=6MiB, per-file<=5MiB,
one sequential acquisition process<=100seconds+10cleanup, eachrequest<=18seconds,
no retry. Preserve .part files and logs on failure; no mirror/package fallback.
Expected data SHA256s recorded from the official-dataset checksum metadata:
train17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465;
test3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14.
Original source cache stays local; publish URLs/hashes and the upstream MIT notice.

After successful acquisition, one stdlib CPU audit<=60seconds+10cleanup. No
dependency install, tokenizer/model load, GPU, inference, optimizer or paid API.
Audit all source rows, question-normalization duplicate groups, official split
overlap, conflicting numeric labels for identical normalized questions, and gold
answer parseability. Stop if identical questions have conflicting numeric labels.
Do NOT execute the Torch-dependent dataset
module: extract only ANS_RE/INVALID_ANS/extract_answer/is_correct via a restricted
AST subset, retain the original source hash and license. No generated model answers
or real Executor scores exist. All parser calls are CPU gold/handwritten fixtures.

Compare two explicitly different candidate metrics: (1) untouched official
first-#### exact-string compatibility; (2) unique final-line #### answer, parsed
as an exact rational (finite decimal, integer, comma grouping or fraction), with
no arbitrary eval/float tolerance. Reject nonfinal/multiple markers, malformed
numbers, NaN/inf/expressions, trailing prose/units and denominator0. Record format
validity separately. This is a NEW candidate task contract, not a silent patch
of IFEval or previously trained reward. Correct final number does not prove a
correct explanation, and stricter formatting can reject semantically correct prose.

Fixed20 handwritten fixtures and all official gold answers. Stop on any failed
expected fixture/gold parser or source identity, retaining partial outputs; do not
extend the fixture set after observing results. Exact source counts are measured,
not assumed from README approximations. Metadata-only selection: NFKC+whitespace
question groups, exclude cross-official-split groups from the candidate manifest
if any; sort groups bySHA256(question). From official train allocate pilot16,
train64,dev16,transfer_support16; from official test iid_query32,transfer_query32.
No score filtering or reallocation. This is same-distribution question separation,
NOT family-OOD or proof of no pretraining contamination. Keep all unused rows.

Artifacts<=16MiB including local sources and overnight cumulative<=2GiB. Original
failures remain terminal, overnight GPU allowance0, no new work after08:00 China.
Freeze a concrete zero-training capability proposal and costed Outcome/Full/Sparse/
frozen-search protocol after the audit; no actual model pilot or large experiment
is authorized by this offline preparation.
