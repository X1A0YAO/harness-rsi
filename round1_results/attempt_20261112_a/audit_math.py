"""Independent exact audit; no model, tensor libraries, or remote services."""
import importlib.util
import itertools
import math
from pathlib import Path

source = Path(__file__).resolve().parents[2] / "harness_rsi_4060_smoke.py"
spec = importlib.util.spec_from_file_location("pilot", source)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
pilot.self_test()
checks = 0
for state in itertools.product((0, 1), repeat=2):
    assert pilot.reward(state, (None, None)) == 0
    for logits in ([0.27, -0.46], [-2.0, 1.5], [0.0, 0.0]):
        def objective(z):
            ps = [1 / (1 + math.exp(-v)) for v in z]
            return sum(math.prod(ps[j] if a[j] else 1 - ps[j] for j in range(2))
                       * pilot.reward(state, a) for a in itertools.product((0, 1), repeat=2))
        ps = [1 / (1 + math.exp(-v)) for v in logits]
        full, sparse = [0., 0.], [0., 0.]
        for a in itertools.product((0, 1), repeat=2):
            pa = math.prod(ps[j] if a[j] else 1-ps[j] for j in range(2))
            r = pilot.reward(state, a)
            for selected in range(2):
                deleted = list(a)
                deleted[selected] = None
                sparse[selected] += pa * 0.5 * 2 * (r-pilot.reward(state, tuple(deleted))) * (a[selected]-ps[selected])
            for j in range(2):
                full[j] += pa * r * (a[j]-ps[j])
        for j in range(2):
            up, down = list(logits), list(logits)
            up[j] += 1e-5
            down[j] -= 1e-5
            fd = (objective(up)-objective(down))/2e-5
            assert math.isclose(sparse[j], fd, abs_tol=1e-8)
            assert math.isclose(full[j], fd, abs_tol=1e-8)
            checks += 1
    for j in range(2):
        edits = [None, None]
        edits[j] = 0
        assert pilot.reward(state, tuple(edits)) != pilot.reward(state, (None, None))
print(f"PASS: {checks} gradient coordinates; all four contexts; full and sparse PG; deletion differs from zero")
