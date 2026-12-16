"""Tests never load an LLM, run Pi or make network requests."""
from __future__ import annotations
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import mentor
from .backend import apply_edits
from .config import Config, Engineer, Harness, Mentor, TaskPool, Task, digest, load, read, tasks_from
from .fixtures import FakeJudge, Script, fixture
from .runner import evolve, audit, engineer_step, verify
from .selection import compare, advantages, inherit, Pool, settle

MODE = "SYNTHETIC_ONLY"


def row(bits, label):
    return {str(i): dict(ok=int(bit), behavior=f"{label}/{bit}", seed=i, source=label)
            for i, bit in enumerate(bits)}


def c(key, bits):
    return compare(key, key, row("11000", "parent"), row(bits, key), .5)


def config(level="L1", pool="P0", train=False, mode="recursive", rounds=3):
    return Config(rounds=rounds, engineer=Engineer(trainable=train),
                  harness=Harness(mode=mode), task_pool=TaskPool(mode=pool),
                  mentor=Mentor(level=level, window=2))


class Scoring(unittest.TestCase):
    def test_draft_example(self):
        a = [c("A1", "11110"), c("A2", "10100"), c("A3", "11100"), c("A4", "10000")]
        b = [c("B1", "11100"), c("B2", "10100"), c("B3", "10000"), c("B4", "11000")]
        first, ra = settle(a, Config(), 1)
        second, rb = settle(b, Config(), 1)
        self.assertAlmostEqual(ra["M"], .275)
        self.assertAlmostEqual(rb["M"], .125)
        self.assertAlmostEqual(a[0].advantage, .3666666666666667)
        self.assertAlmostEqual(b[0].advantage, .2)
        self.assertAlmostEqual(rb["M"]-ra["M"], -.15)
        self.assertEqual(inherit([first, second], {}, 42, 1)[0].key, "A1")
        checks = {"parent": row("1100", "p"), "A1": row("1011", "a"), "B1": row("1111", "b")}
        self.assertEqual(inherit([first, second], checks, 42, 1)[0].key, "B1")
        self.assertEqual(a[1].delta, 0)
        self.assertEqual(a[1].reward, .1)
        self.assertTrue(a[1].eligible)

    def test_unchanged_and_negative_never_inherit(self):
        base = row("11000", "h")
        copy = compare("A1", "other", base, base, .5)
        negative = c("A2", "10000")
        self.assertIsNone(settle([copy, negative], config(), 1)[0])
        self.assertEqual(inherit([], {}, 1, 1), (None, "no_eligible_candidate"))
        good = c("A1", "11000")
        checks = {"parent": row("11", "p"), "A1": row("10", "a")}
        self.assertEqual(inherit([good], checks, 1, 1), (None, "pool_regression"))
        checks["A1"] = row("11", "a")
        self.assertEqual(inherit([good], checks, 1, 1), (good, "neutral"))
        with self.assertRaises(ValueError):
            compare("X", "x", base, {}, .5)

    def test_rank_by_net_not_discounted_reward(self):
        a = compare("a", "a", row("111000", "p"), row("000111", "a"), .5)
        b = compare("b", "b", row("111000", "p"), row("111100", "b"), .5)
        self.assertGreater(a.reward, b.reward)
        self.assertEqual(settle([a, b], config(), 1)[0], b)

    def test_rloo_and_equal_gradient_weights(self):
        self.assertEqual(advantages([.25]*4, 1), [0.]*4)
        self.assertEqual(advantages([.25]*4, .5), [.125]*4)
        class Capture:
            def learn(self, role, weighted):
                return role, weighted
        groups = {b: [c(b+str(i), "11100") for i in range(4)] for b in "AB"}
        for group in groups.values():
            settle(group, config(), 2)
        samples = {b: {p.key: p.key for p in group} for b, group in groups.items()}
        name, pairs = engineer_step(config(train=True), groups, samples, Capture())
        self.assertEqual(name, "engineer")
        self.assertEqual(len(pairs), 8)
        for key, weight in pairs:
            self.assertAlmostEqual(weight, .1/8)
        self.assertEqual(engineer_step(config(), groups, samples, None)["reason"], "frozen")

    def test_atomic_delivery(self):
        parent = {"a.ts": "X = 3"}
        def edit(name, source):
            return dict(path=name, old=source, new="9")
        def response(items):
            return {"text": json.dumps(dict(diagnosis="test", edits=items))}
        self.assertEqual(apply_edits(parent, response([edit("a.ts", "3")]))[0]["a.ts"], "X = 9")
        for bad in [edit("../escape", "3"), edit("a.ts", "missing")]:
            with self.assertRaises(ValueError):
                apply_edits(parent, response([edit("a.ts", "3"), bad]))
        self.assertEqual(parent["a.ts"], "X = 3")
        with self.assertRaisesRegex(ValueError, "whole-file"):
            apply_edits(parent, response([edit("a.ts", "X = 3")]))
        with self.assertRaisesRegex(ValueError, "invalid delivery"):
            apply_edits(parent, {"text": json.dumps(dict(diagnosis="test", edits=[], source=parent))})
        with self.assertRaises(ValueError):
            apply_edits(parent, dict(response([]), truncated=True))


class Selection(unittest.TestCase):
    def test_default_and_split_contract(self):
        for cfg in (Config(), load(Path(__file__).with_name("experiment.json"))):
            self.assertEqual((cfg.engineer.input_tokens, cfg.engineer.output_tokens), (16384, 4096))
            self.assertEqual(cfg.solver.tokens, 8192)
            self.assertFalse(cfg.hidden_scoring)
            self.assertEqual(cfg.task_pool, TaskPool(mode="P2", capacity=32, check_size=4))
            self.assertEqual(cfg.upper_bound()["task_runs"], 298)
            data, _ = fixture(cfg)
            self.assertEqual({d.split for d in data.values()}, {"public", "audit"})
            rows = [asdict(t) for t in data.values()]
            with self.assertRaisesRegex(ValueError, "insufficient hidden"):
                tasks_from(rows, replace(cfg, hidden_scoring=True))
            with self.assertRaisesRegex(ValueError, "missing isolated audit"):
                tasks_from([r for r in rows if r["split"] != "audit"], cfg)
            with self.assertRaisesRegex(ValueError, "no reusable public"):
                tasks_from([dict(r, reusable=False) for r in rows], cfg)
            with self.assertRaisesRegex(ValueError, "Boolean"):
                replace(cfg, hidden_scoring="false")

    def test_pool_modes(self):
        data = {str(i): Task(str(i), str(i), str(i), "public", True) for i in range(5)}
        table = {"parent": row("10000", "p"), "a": row("11100", "a"), "b": row("10100", "b")}
        table["duplicate"] = table["b"]
        data["4"] = replace(data["4"], reusable=False)
        for mode, expected in [("P0", []), ("P1", list("0123")), ("P2", list("12"))]:
            pool = Pool(config(pool=mode))
            pool.refresh(1, data, table, {})
            self.assertEqual(sorted(pool.cards), expected)
            if mode == "P2":
                self.assertAlmostEqual(pool.cards["1"]["d"], 2/9)
                pool.refresh(2, data, {}, {"parent": table["parent"], "a": table["parent"]})
                self.assertEqual(pool.cards["1"]["last"], 1)
                pool.refresh(3, data, {}, table)
                self.assertEqual(pool.cards["1"]["last"], 3)
        data["1"] = replace(data["1"], split="score")
        data["2"] = replace(data["2"], split="audit")
        pool = Pool(Config())
        pool.refresh(1, data, table, {})
        self.assertFalse(pool.cards)

    def test_capacity_and_fair_draws(self):
        data = {str(i): Task(str(i), str(i), str(i), "public", True) for i in range(64)}
        for m in ("P1", "P2"):
            p = Pool(config(pool=m))
            p.refresh(1, data, {"parent": row("0"*64, "p"), "a": row("1"*64, "a")}, {})
            self.assertEqual(len(p.cards), 32)
            self.assertEqual(len(set(p.draw(2))), 4)
            self.assertEqual(p.draw(2), Pool(config(pool=m), p.cards).draw(2))
            if m == "P2":
                removed = next(i for i in data if i not in p.cards)
                p.refresh(2, data, {"parent": row("0"*64, "p"),
                                    "a": row("".join("1" if q == removed else "0" for q in data), "a")}, {})
                self.assertEqual(p.cards[removed]["last"], 2)
                self.assertEqual(len(p.cards), 32)

    def test_l2_mlp(self):
        m = mentor.MLP(42)
        self.assertEqual(sum(len(row) for layer in m.weights for row in layer), 321)
        x = mentor.features("case", [], Mentor())
        self.assertEqual(x, [0.]*10)
        before = m.learn(x, .5, .01)
        self.assertLess(m.learn(x, .5, .01), before)

    def test_no_leakage_or_silent_fallback(self):
        for level in ["L1-D", "L2", "L3", "L4"]:
            for pool in ["P0", "P1"]:
                with self.assertRaises(ValueError):
                    config(level, pool)
        with self.assertRaises(ValueError):
            config(mode="static", train=True)
        for k, v in [("id", "a"), ("group", "a"), ("text", " TASK  A "), ("reusable", True)]:
            rows = [dict(id="a", text="task A", group="a", split="public"),
                    dict(id="b", text="task B", group="b", split="audit")]
            rows[1][k] = v
            with self.assertRaises(ValueError):
                tasks_from(rows, config(mode="static"))

    def test_sampling_and_l4_gradient(self):
        public = {str(i): f"case {i}" for i in range(10)}
        def plan(level, n):
            cards = {f"h{i}": dict(text=f"case {i}") for i in range(n)}
            return mentor.select(config(level, "P2"), 2, public, cards, {}, [], mentor.MLP(1), Script())
        a = plan("L1", 0)["A"]
        for level in ["L1-D", "L2", "L3", "L4"]:
            x = plan(level, 3)
            self.assertEqual(a, x["A"])
            self.assertEqual(x["B"]["origin"], "defect")
            self.assertNotIn(x["B"]["center"], x["B"]["tasks"])
            self.assertEqual(len(set(x["B"]["tasks"])), 5)
        self.assertEqual(plan("L4", 0)["decision"], "cold_start")
        cfg, pending = config("L4", "P2"), []
        rs = {"A": {"M": .275}, "B": {"M": .125}}
        class Capture:
            def learn(self, role, weighted):
                self.items = weighted
                return {"updated": True}
        agent = Capture()
        mentor.update(cfg, 1, plan("L4", 1), rs, None, pending, agent)
        self.assertFalse(pending)
        actual = plan("L4", 2)
        mentor.update(cfg, 2, actual, rs, None, pending, agent)
        self.assertEqual(len(agent.items), 1)
        self.assertEqual(agent.items[0][0], actual["action"])
        self.assertAlmostEqual(agent.items[0][1], -.15)
        self.assertFalse(pending)


class Flow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)

    def test_branch_scoring_and_overlap(self):
        # Only A contains a second bit-0 task. A and B both see public-0.
        plan = dict(A=dict(tasks=[f"public-{i}" for i in (0, 1, 2, 3, 4)]),
                    B=dict(tasks=[f"public-{i}" for i in (0, 5, 6, 7, 9)]),
                    overlap=["public-0"], action=None, decision="fresh")

        class SamePatch(Script):
            def propose(self, request, key):
                return super().propose(request, 0)  # All 8 candidates make the same edit.

        for hidden in (False, True):
            cfg = Config(rounds=1, hidden_scoring=hidden, scoring=2)
            data, initial = fixture(cfg)
            out = self.home/f"paired-{hidden}"
            with patch.object(mentor, "select", return_value=plan):
                evolve(cfg, data, initial, SamePatch(), FakeJudge(), out, MODE)
            folder = out/"r001"
            state = read(folder/"state.json")
            scores = read(folder/"scores.json")
            report = read(folder/"round.json")
            calls = [json.loads(line) for line in (folder/"episodes.jsonl").read_text().splitlines()]
            parents = [x for x in calls if x["event"] == "started" and x["slot"] == "parent"
                       and x["phase"] == "feedback"]
            self.assertEqual(len(parents), 9)
            self.assertEqual(report["reward_source"], "hidden" if hidden else "feedback")
            self.assertEqual(set(state["cards"]), {"public-0", "public-4"})
            self.assertEqual(state["cards"]["public-0"]["count"], 2)
            self.assertEqual(state["cards"]["public-0"]["d"], .25)
            self.assertEqual(state["history"][0]["wrong"], 8*(2 if hidden else 5))
            self.assertEqual(report["tasks"], 49 + (18 if hidden else 0))
            self.assertLessEqual(report["tasks"], cfg.upper_bound()["task_runs"])
            feedback = read(folder/"feedback_scores.json") if hidden else scores
            self.assertEqual(len(feedback["parent"]), 9)
            for b in ("A", "B"):
                ids = set(plan[b]["tasks"])
                self.assertEqual(set(feedback[b+"1"]), ids)
                for q in ids:
                    self.assertEqual(feedback[b+"1"][q]["seed"], feedback["parent"][q]["seed"])
                expected = {"score-0", "score-1"} if hidden else ids
                self.assertEqual(set(scores[b+"1"]), expected)
                self.assertEqual(set(report["reward_ids"][b]), expected)
                expected_gain = .5 if hidden else (.4 if b == "A" else .2)
                self.assertAlmostEqual(report["reward"][b]["E"], expected_gain)
            check = audit(cfg, data, initial, FakeJudge(), out, self.home/f"audit-{hidden}", MODE)
            self.assertEqual(set(check["rounds"][-1]["scores"]), {q for q in data if data[q].split == "audit"})

    def test_switch_matrix(self):
        for h, hidden in product(("reset", "recursive"), (False, True)):
            for flag in (False, True):
                for p in ("P0", "P1", "P2"):
                    levels = ["L0", "L1"] + (["L1-D", "L2", "L3", "L4"] if p == "P2" else [])
                    for m in levels:
                        cfg = replace(config(m, p, flag, h), hidden_scoring=hidden)
                        tasks, initial = fixture(cfg)
                        out = self.home/f"{h}-{flag}-{m}-{p}-{hidden}"
                        pol = Script()
                        result = evolve(cfg, tasks, initial, pol, FakeJudge(), out, MODE)
                        self.assertEqual(result["completed"], 3)
                        self.assertEqual(pol.calls["engineer"] > 0, flag)
                        if m != "L4":
                            self.assertEqual(pol.calls["mentor"], 0)
                        used, scored = set(), set()
                        runs = 0
                        for t in (1, 2, 3):
                            folder = out/f"r{t:03}"
                            verify(folder)
                            report = read(folder/"round.json")
                            runs += report["tasks"]
                            self.assertEqual(len(report["candidates"]), 8)
                            self.assertEqual(report["parent"], digest(initial if h == "reset" else
                                read(out/f"r{t-1:03}"/"retained.json")))
                            self.assertNotIn("audit-", (folder/"episodes.jsonl").read_text())
                            self.assertNotIn("score-", (folder/"input-A.json").read_text())
                            plan = read(folder/"plan.json")
                            feedback = set(plan["A"]["tasks"] + plan["B"]["tasks"])
                            ids = set(read(folder/"scores.json")["parent"])
                            self.assertTrue(all(tasks[i].split == ("score" if hidden else "public") for i in ids))
                            if not hidden:
                                self.assertEqual(ids, feedback)
                            self.assertFalse(scored & ids)
                            scored.update(ids)
                            self.assertFalse(used & feedback)
                            self.assertFalse(used & ids)
                            self.assertTrue(set(report["check_ids"]) <= used)
                            used.update(feedback)
                            self.assertTrue(set(read(folder/"state.json")["cards"]) <= used)
                            if p == "P0" or t == 1:
                                self.assertEqual(report["check_ids"], [])
                        self.assertLessEqual(runs, cfg.upper_bound()["task_runs"])

    def test_static_and_audit(self):
        cfg = config(mode="static")
        tasks, initial = fixture(cfg)
        folder = self.home/"static"
        evolve(cfg, tasks, initial, None, None, folder, MODE)
        r = audit(cfg, tasks, initial, FakeJudge(), folder, self.home/"eval", MODE)
        self.assertEqual(r["executions"], 9)
        self.assertEqual(len(r["rounds"]), 1)

    def test_fault_stops_and_no_overwrite(self):
        class Failing:
            def run(self, *a):
                raise TimeoutError("simulated")
        cfg = config()
        data, files = fixture(cfg)
        out = self.home/"interrupted"
        with self.assertRaises(TimeoutError):
            evolve(cfg, data, files, Script(), Failing(), out, MODE)
        self.assertFalse((out/"complete.json").exists())
        self.assertTrue((out/"r001.pending"/"failed.json").exists())
        with self.assertRaises(RuntimeError):
            evolve(cfg, data, files, Script(), FakeJudge(), out, MODE, resume=True)
        with self.assertRaises(FileExistsError):
            evolve(cfg, data, files, Script(), FakeJudge(), out, MODE)

    def test_resume_and_integrity(self):
        cfg = config("L4", "P2", True, rounds=5)
        data, files = fixture(cfg)
        def run(path, **kwargs):
            return evolve(cfg, data, files, Script(), FakeJudge(), self.home/path, MODE, **kwargs)
        full = run("full")
        self.assertEqual(run("resume", stop_after=3)["status"], "paused")
        self.assertEqual(run("resume", resume=True), full)
        for f in ("state.json", "plan.json", "fixture.json"):
            self.assertEqual(read(self.home/"full/r005"/f), read(self.home/"resume/r005"/f))
        with self.assertRaises(ValueError):
            evolve(replace(cfg, seed=9), data, files, Script(), FakeJudge(),
                   self.home/"resume", MODE, resume=True)
        (self.home/"resume/r001/parent.json").write_text("{}", encoding="utf8")
        with self.assertRaises(ValueError):
            run("resume", resume=True)


if __name__ == "__main__":
    unittest.main()
