# Language-checker semantics — isolated CPU fixtures

Question: do the three frozen language/case checkers' exception-through-success
branches occur on ordinary degenerate strings, and do formal passes imply relevant
answers? Test only handwritten responses; no IFEval task responses, model, Harness
run, policy training, GPU or paid API. Keep the upstream source and candidate split
unchanged. Public PyPI access is dependency acquisition, not paid inference.

Source revision stays f8d6d14a1fc6eaef606d7d1e1fa4e96ee09afb81. Check the prior
SOURCE_MANIFEST before copying4 unchanged modules into a local package, with its
LICENSE and a new empty __init__.py. Do not monkeypatch detectors/checkers or rewrite
their scores. Dependency imports are the first execution of this upstream verifier.

Environment: one new Python3.10 venv inside this directory; do not install into the
training/plot/system environment. Runtime pins absl-py2.3.1,langdetect1.0.9,nltk3.9.2,
immutabledict4.2.2; build tool setuptools80.9.0. Resolve remaining dependencies once,
save every downloaded distribution hash and installed version. Download into an
owned wheelhouse (<=24files,<=128MiB), install from it with no index and no build
isolation. No NLTK downloader or sentence resource retrieval. Record unresolved
hermetic-build limits; a source-distribution hash is not a built-wheel hash.

Setup is one attempt: create venv; download/install build tool; download runtime
requirements; offline install; pip check; freeze environment. HTTP retries0,
per-request timeout30s, overall600s plus10s termination; own folder<=256MiB. Keep
all partial stages/logs if a stage fails, stop without dependency changes/retry.

Fixture grid frozen in fixtures.json:6 synthetic contexts,15 responses, detector
seeds0and1. Set DetectorFactory.seed before detection as package documentation
specifies. At most30 direct detection calls +180 strict-evaluation calls (at most
240 individual checker invocations). No Monte Carlo, response/seed replacement,
actual dataset scoring or adaptive expansion. Block socket connections during
tests. Test wall limit180s plus10s cleanup, explicit fixture data<=64MiB.

Persist each detection and strict result before checking gates. Implementation
gates: empty/whitespace fails every strict context; the predeclared long English,
French, case and JSON positive controls pass; digit/punctuation strings fail the
pure case checkers. Failures stop and retain measurements. The scientific question
does not require any degenerate string to pass; null signals remain valid results.

Report seed differences, all outputs, mutually incompatible language contexts,
and relevant/irrelevant answer limitations descriptively. No estimated exploit
rate, model behavior, benchmark score, RL advantage or actual transfer claim.
All outputs exclusive-create; no retry of setup or fixture execution. New work
must start before the existing08:00cutoff. Zero changes to the old optimizer check,
old training gate/reward or stopped long experiment.
