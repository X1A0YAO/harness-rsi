# Design record

Draft001 is preserved in draft_001/: it removed the copied sentence together with
its newline and did not directly pin backend_trace.jsonl. Before publication the
design was corrected to preserve the separator and directly pin the frozen shared
feedback source. DESIGN_CHECKS_V2.json validates the current scope; the earlier
DESIGN_CHECKS.json and draft files do not authorise or describe the final hash.
Both checks were stdlib-only; no model, tokenizer or GPU was used.
