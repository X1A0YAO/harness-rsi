# Overnight scope and cumulative accounting

The coordinating chat conveyed the user's request to continue exploration after
the main experiment and deliver results by the morning. The actual user message
was verified using read_thread, not inferred from an automatic goal continuation:

> 我马上要下班了，请你帮我设置定时任务，当主聊天实验完成后，让他继续探索可能性。明早我来收结果。

Source chat `01a1d340-7fed-7a21-84ca-544dd438c3f7`, user message
`01a1d57a-e927-7481-98d1-a81460e6231d`. The existing heartbeat is `harness-rsi`,
bound to main chat `01a1cfe8-866b-7773-b814-d9c41844aa1e`, every30minutes until
2026-11-14 08:30 Asia/Shanghai. No duplicate automation or worker is created.

The conveyed task and verified automation prompt explicitly state: if the original
experiment fails, only offline analysis/preparation is allowed; do not retry or
bypass its gate. The original six-hour execution is terminal STOP_NO_RETRY with
only16Exact-J updates, zero completed paired seeds. Therefore this night's
effective GPU allowance is **zero**, despite conditional ceilings of2probes,
60minutes and96updates had the original experiment completed successfully.

Across all wakes, keep cumulative state here. Maximum new artifacts2GiB; paid APIs,
system changes, larger models, undeclared training and actual real-Harness runs
are prohibited. No new experiments after2026-11-14 08:00; write MORNING_REPORT.md
by08:30. Late wakes only summarize existing artifacts. Large future experiments
remain proposals for user review. Pause the existing heartbeat after final morning
delivery; do not mark the broader ACL goal complete.

Old separately approved GPU diagnostics predating this authorization are historical
evidence, not newly authorized overnight probes. This record does not rewrite
their budgets or the stopped long-run protocol.
