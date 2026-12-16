"""Recompute the frozen Pi pilot summary from the public projections. No model or network."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE / "evidence"


def read(name):
    with (E / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def check(ok, detail):
    if not ok:
        raise ValueError(f"Inconsistent public evidence: {detail}")


def verify():
    run = json.loads((E / "run.json").read_bytes())
    plans = json.loads((E / "plans.json").read_bytes())
    cfg = json.loads((HERE / "frozen10/config.example.json").read_bytes())
    check(digest(plans) == run["plan_hash"], "plan hash")
    check(run["weight_updates"] == 0 and not cfg["engineer"]["trainable"], "frozen mode")
    rounds, slots, tasks = read("rounds.csv"), read("slots.csv"), read("tasks.csv")
    check(len(rounds) == run["rounds"] == 10 and len(slots) == 80, "batch size")
    contract = json.loads((HERE / "budget/registered.json").read_bytes())
    first = plans["1"]["plan"]
    questions = set(first["A"]["tasks"] + first["B"]["tasks"])
    check(contract["source"] == run["initial"] and not contract["trainable"], "H0")
    schedule = contract["schedule"]
    check(len(questions) == 6 and set(contract["tasks"]) == questions, "budget questions")
    check(len(schedule) == 18 and {tuple(x) for x in schedule} ==
          {(q, cap) for q in questions for cap in (8,16,32)}, "budget schedule")
    check(sum(cap for q, cap in schedule) == contract["limits"]["calls"], "budget cap")
    for q, t in contract["tasks"].items():
        check(int(digest([42, 2, "feedback", q])[:15], 16) == t["seed"], q)
    rows, pairs = {}, defaultdict(dict)
    for r in tasks:
        key = r["i"], r["q"], r["source"]
        check(key not in rows, key)
        rows[key] = r
        check(int(r["calls"]) == sum(int(r[k]) for k in ("answered", "before_http", "unknown")), key)
        check(0 <= int(r["calls"]) <= 8 and 0 <= int(r["outputs"]) <= 8192, key)
        check((r["ok"] in ("0", "1")) == (r["status"] == "scored"), key)
    for x in read("pairs.csv"):
        pair = pairs[x["i"], x["slot"]]
        check(x["task"] not in pair, x)
        pair[x["task"]] = x
    counts = Counter()
    delivery = read("delivery.csv")
    check(len(delivery) == len(slots), "deliveries")
    for a, b in zip(delivery, slots):
        check((a["i"], a["key"], a["normalized_edit"], a["normalized_parse"]) ==
              (b["i"], b["key"], b["modified"], b["parsed"]), b["key"])
        counts["strict_edits"] += a["strict_edit"] == "True"
        counts["normalized_parse"] += a["normalized_parse"] == "True"
        counts["loaded"] += int(b["loaded"]) > 0
    check(sum(int(s["engineer_output"]) for s in delivery) == run["counts"]["engineer_out"], "generation cost")
    h = run["initial"]
    for i, row in enumerate(rounds, 1):
        idx = str(i)
        plan = plans[idx]["plan"]
        check(row["i"] == idx and row["parent"] == h, f"parent of {i}")
        ids = set(plan["A"]["tasks"] + plan["B"]["tasks"])
        check({q for t, q, src in rows if t == idx and src == h} == ids, f"tasks of {i}")
        batch = {s["key"]: s for s in slots if s["i"] == idx}
        check(set(batch) == {b + str(j) for b in "AB" for j in range(1, 5)}, i)
        for group in "AB":
            arm = [s for key, s in batch.items() if key.startswith(group)]
            known = all(s["reward"] != "" for s in arm)
            counts["defined_groups"] += known
            for s in arm:
                key = idx, s["key"]
                obs = pairs[key]
                check(len(obs) == 5 and set(obs) == set(plan[group]["tasks"]), key)
                check((s["modified"] == "True") == bool(s["source"] and s["source"] != h), key)
                counts["source_edits"] += s["modified"] == "True"
                deltas = []
                for q, x in obs.items():
                    seed = int(digest([run["seed"], i + 1, "feedback", q])[:15], 16)
                    check(seed == int(x["matched_seed"]) and x["source"] == s["source"], key)
                    check(rows[idx, q, h]["ok"] == x["parent"], key)
                    child = rows.get((idx, q, x["source"]), {}).get("ok", "")
                    check(child == x["child"], key)
                    if x["child"] and x["parent"]:
                        deltas.append(int(x["child"]) - int(x["parent"]))
                if s["modified"] == "True" and len(deltas) == 5:
                    counts["complete_edits"] += 1
                    u, v = deltas.count(1), deltas.count(-1)
                    check(float(s["delta"]) == (u - v) / 5, key)
                    check(float(s["reward"]) == (u - cfg["engineer"]["penalty"] * v) / 5, key)
                    counts["rescues"] += u
                    counts["regressions"] += v
                elif s["error"] == "infrastructure_missing":
                    check(not s["delta"] and not s["reward"], key)
                elif s["error"]:
                    check(float(s["reward"]) == -cfg["engineer"]["invalid_penalty"], key)
                else:
                    check(s["source"] == h and float(s["reward"]) == 0, key)
                if known:
                    other = math.fsum(float(y["reward"]) for y in arm if y is not s) / 3
                    target = float(s["reward"]) - cfg["engineer"]["rho"] * other
                    check(math.isclose(float(s["advantage"]), target, abs_tol=1e-10), key)
                else:
                    check(s["advantage"] == "", key)
            counts["nonzero_groups"] += known and any(float(s["advantage"]) != 0 for s in arm)
        if row["winner"]:
            win = batch[row["winner"]]
            check(win["changed"] == "True" and not win["error"] and float(win["delta"]) >= 0, i)
            h = win["source"]
            counts["inherited"] += 1
        check(h == row["retained"], f"retained program in {i}")
    check(h == run["program"], "final program")
    for column, metric in (("calls", "calls"), ("inputs", "input_tokens"), ("outputs", "output_tokens")):
        counts[metric] = sum(int(t[column]) for t in tasks)
        check(counts[metric] == run["counts"][metric], metric)
    for parent, label in (("True", "parent"), ("False", "child")):
        graded = [t for t in tasks if t["is_parent"] == parent and t["status"] == "scored"]
        counts[label + "_scored"] = len(graded)
        counts[label + "_correct"] = sum(int(r["ok"]) for r in graded)
        counts[label + "_at_cap"] = sum(r["calls"] == "8" or r["outputs"] == "8192" for r in graded)
    counts["distinct_scored_tasks"] = len({r["q"] for r in tasks if r["status"] == "scored"})
    counts["missing"] = sum(r["status"] == "infrastructure_missing" for r in tasks)
    check(counts["missing"] == run["counts"]["missing"], "missing executions")
    print(json.dumps(dict(counts), indent=2, sort_keys=True))


if __name__ == "__main__":
    verify()
