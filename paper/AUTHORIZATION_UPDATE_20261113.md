# Experiment authorization update — 2026-11-13

The researcher explicitly instructed in the coordinating chat:

> 合适的时候告诉主聊天，小规模实验不用先询问。大规模的实验再申请批准

This was verified by reading the actual user message, not inferred from a standing
goal continuation or an agent's interpretation. Source: local chat
01a1d340-7fed-7a21-84ca-544dd438c3f7, user message
01a1d45f-d4d1-71c0-934e-e5d20c98e3ed. Its instruction explicitly requested communication
to this main chat. No exact numerical small/large threshold was supplied.

Going forward, necessary small local diagnostics/pilots may proceed without separate
questions, after recording purpose, fixed settings, budget and stop rules. The scope
must remain reasonable for the existing single8GB card and previous pilots. Large
experiments still require a concrete plan, resource estimates, stop rules and user
approval. A large experiment must not be split into nominally small runs to evade
this requirement. No paid APIs. Preserve failures, data, sources and reproducibility.

Earlier generic route wording requiring approval before every new small diagnostic
is superseded. Historical exact-scope records and stopped attempts remain unchanged;
this update is not retroactive permission to overwrite or resume an interrupted run.
An explicit pause applying to a particular experiment must still be honored. The
recent allocation-only experiment is completed; its no-model/no-training scope was
honored and is not rewritten. A newly recorded small experiment may use this newer
standing authorization as its basis, while keeping its own finite scope.

The next recorded scope is one instrumented native-path model load, at most8no-grad
policy forwards,0training updates,600seconds plus30seconds termination grace. It is
an engineering diagnostic to unblock the positive controls, not a new algorithm,
model-size sweep or real Harness evaluation. Its local approval record identifies
this standing authorization; it must not claim the user separately reviewed every
line of that new diagnostic plan.
