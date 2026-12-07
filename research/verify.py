"""Offline checks on published summaries. No model, database or network access."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O so assertions are enabled")


def table(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def data(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


audit = data("audit.json")
pairs = table("PAIRS.csv")
candidates = {x["key"]: x for x in table("candidates.csv")}
assert (len(audit["rounds"]), len(pairs), len(candidates)) == (20, 320, 80)
version = updates = 0
previous = None
for n, row in enumerate(audit["rounds"], 1):
    assert row["round"] == n
    eligible = []
    for i, expected in enumerate(row["rewards"]):
        slots = [x for x in pairs if int(x["round"]) == n and int(x["slot"]) == i]
        assert len(slots) == len({x["task"] for x in slots}) == 4
        # Missing execution gets zero child credit under this run's contract.
        gain = sum(int(x["child"] or 0) - int(x["parent"]) for x in slots) / 4
        record = candidates[f"r{n:02}/E{i}"]
        assert gain == expected == float(record["reward"])
        adv = gain - (sum(row["rewards"]) - gain) / 3
        assert math.isclose(adv, row["advantages"][i], abs_tol=1e-9)
        assert math.isclose(adv, float(record["advantage"]), abs_tol=1e-9)
        if gain > 0 and all(x["legal"] == "True" for x in slots):
            eligible.append((gain, -i))
    chosen = -max(eligible)[1] if eligible else None
    assert chosen == row["chosen"]
    version += int(chosen is not None)
    src = (ROOT / f"H{version}.py").read_bytes()
    assert row["version"] == version and hashlib.sha256(src).hexdigest() == row["source"]
    u = row["update"]
    assert previous is None or previous == u["before"]
    previous = u["after"]
    assert u["updated"] == (u["before"] != u["after"]) == (u["delta"] > 0)
    updates += int(u["updated"])
assert (updates, version) == (9, 3)
print("Updates", updates, "final version", version)
flat = [x for x in candidates.values() if float(x["reward"]) == 0]
assert Counter(x["kind"] for x in flat) == dict(invalid=4, copy=14, same_trace=19, changed_trace=33)
assert sum((x["public_1064"], x["history_1064"], x["diagnosis_1064"]) ==
           ("False", "True", "True") for x in flat) == 47
for split, size, expected in [("new", 18, [4,9,10]), ("final", 16, [0,3,3])]:
    rows = [x for x in table("FINAL_PAIRS.csv") if x["split"] == split]
    assert len(rows) == len({x["task"] for x in rows}) == size
    scores = [sum(int(x[k]) for x in rows) for k in ("H0","round5","round20")]
    assert scores == expected
    if split == "new":
        assert [sum(int(x[k]) for x in rows) for k in ("H0_calls","round5_calls","round20_calls")] == [57,40,39]
    print(split, size, scores)
for arm in ("initial", "trained"):
    assert audit["common"][arm]["final"]["child"] == 4
    assert audit["common"][arm]["final"]["n"] == 8
frozen = data("frozen/AUDIT.json")
matched = table("frozen/MATCH.csv")
assert len(matched) == frozen["completed"]
for k in ("n","frozen","trained","wins","ties","losses"):
    assert sum(int(x[k]) for x in matched) == frozen["selected"][k]
print("Frozen snapshot", len(matched), frozen["selected"])
