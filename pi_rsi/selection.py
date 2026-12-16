"""Scoring, P0 / P1 / P2 and deterministic, paired inheritance."""
from __future__ import annotations
from dataclasses import dataclass
from math import fsum
from .config import need, rng, seed


def advantages(rewards, rho):
    need(len(rewards) >= 2, "RLOO requires at least two candidates")
    return [r - rho*fsum(rewards[:i]+rewards[i+1:])/(len(rewards)-1)
            for i, r in enumerate(rewards)]


@dataclass
class Candidate:
    key: str
    source: str | None
    error: str | None
    rescued: list
    regressed: list
    changed: bool
    delta: float | None
    reward: float
    advantage: float = 0.

    @property
    def eligible(self):
        return not self.error and self.delta is not None and self.delta >= 0 and self.changed


def compare(key, source, parent, child, penalty, error=None, invalid_penalty=1.):
    # Invalid delivery is a policy failure. Never synthesize per-task observations.
    if error:
        return Candidate(key, source, error, [], [], False, None, -invalid_penalty)
    need(bool(parent) and parent.keys() == child.keys(), "incomplete paired scoring")
    u, v, change = [], [], False
    for q, p in parent.items():
        c = child[q]
        need(p["seed"] == c["seed"], "seed mismatch")
        d = c["ok"] - p["ok"]
        if d > 0:
            u.append(q)
        if d < 0:
            v.append(q)
        change |= c["behavior"] != p["behavior"]
    return Candidate(key, source, None, u, v, change, (len(u)-len(v))/len(parent),
                     (len(u)-penalty*len(v))/len(parent))


def settle(group, cfg, t):
    rewards = [c.reward for c in group]
    for c, a in zip(group, advantages(rewards, cfg.engineer.rho)):
        c.advantage = a
    best = max((c.delta for c in group if c.delta is not None), default=0.)
    r_h, r_e = max(0., best), fsum(rewards)/len(group)
    alpha = cfg.mentor.alpha
    winner = max((c for c in group if c.eligible),
                 key=lambda c: (c.delta, seed(cfg.seed, t, "branch", c.key)), default=None)
    return winner, dict(H=r_h, E=r_e, M=alpha*r_h+(1-alpha)*r_e)


def inherit(finalists, checks, root_seed, t):
    if not finalists:
        return None, "no_eligible_candidate"
    if checks:
        need(set(checks) == {"parent", *(c.key for c in finalists)}, "missing pool check")
        for results in checks.values():
            need(bool(results) and results.keys() == checks["parent"].keys() and all(
                x["seed"] == checks["parent"][q]["seed"] for q, x in results.items()),
                "incomplete pool check")
    totals = {k: sum(r["ok"] for r in v.values()) for k, v in checks.items()}
    winner = max(finalists, key=lambda c: (totals.get(c.key, 0), c.delta,
                                           seed(root_seed, t, "inherit", c.key)))
    if checks and totals[winner.key] < totals["parent"]:
        return None, "pool_regression"
    return winner, "positive" if winner.delta > 0 else "neutral"


class Pool:
    def __init__(self, cfg, state=None):
        self.cfg, self.seed = cfg.task_pool, cfg.seed
        self.cards = {} if state is None else dict(state)

    def draw(self, t):
        ids = sorted(self.cards)
        return rng(self.seed, "check", t).sample(ids, min(len(ids), self.cfg.check_size))

    def refresh(self, t, data, feedback, checks):
        if self.cfg.mode == "P0":
            return
        # Each source gets one vote per task, even if many slots deliver the same code.
        for table in (feedback, checks):
            if not table:
                continue
            for q, p in table["parent"].items():
                if data[q].split != "public" or not data[q].reusable:
                    continue
                votes = {r[q]["source"]: r[q]["ok"] for r in table.values() if q in r}
                n, k = len(votes), sum(votes.values())
                disagreement = k*(n-k)/(n*n)
                if self.cfg.mode == "P2" and not disagreement:
                    continue
                if self.cfg.mode == "P1" and table is checks:
                    continue  # old draws must not increase admission probability
                self.cards[q] = dict(id=q, last=t, d=disagreement, successes=k, count=n,
                                     parent_ok=p["ok"])

        def priority(q):
            if self.cfg.mode == "P1":
                # Bottom-k independent, fixed priorities = uniform sampling without replacement.
                return seed(self.seed, "reservoir", q), q
            card = self.cards[q]
            return -card["last"], -card["d"], q

        kept = sorted(self.cards, key=priority)[:self.cfg.capacity]
        self.cards = {q: self.cards[q] for q in kept}
