# Read-only interpreter/bootstrap localization

The failed venv is terminal and will not be bootstrapped/installed again here.
Hypothesis: its home path points at the old venv rather than the physical base
interpreter. Compare metadata/importability, not a second install attempt.

Four fresh CPU children, at most once each: (1)old training-venv interpreter path,
(2)failed copied interpreter path, (3)resolved physical base interpreter path,
(4)import the bundled pip wheel under the original interpreter without calling
pip commands or ensurepip.bootstrap. Use -I -B, block writes/network/subprocess
after Python startup, no package/module downloads. Reading ensurepip.version and
bundled wheel bytes does not install anything. Do not create another venv, run
pip/ensurepip commands, import a verifier/model, edit cfg or delete failed artifacts.

15seconds per child,70seconds total plus10seconds cleanup,<=64MiB explicit data,
<=1MiB output. Record every stdout/stderr/returncode before conclusions. Import or
startup failure is a diagnostic outcome, not grounds to repeat that child. Timeout,
unexpected writing/network or changed source/config hashes stops the scope. Hash
the existing cfg, interpreter bytes, old failure/source/fixture anchors before/after.
Keep logs and a report even if the hypothesis is not supported. No automatic fix
or inference is authorized by a passing read-only diagnostic. Respect08:00cutoff.
