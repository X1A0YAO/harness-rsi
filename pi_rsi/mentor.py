"""One selection per round. No task executor, grader, or audit split is exposed here."""
from __future__ import annotations

from collections import Counter
import math
from .config import need, rng, seed


def grams(text):
    s = " ".join(text.casefold().split())
    return Counter(s[i:i+n] for n in (1, 2, 3) for i in range(len(s)-n+1))


def nearest(query, docs, k):
    """Character TF-IDF fitted only to the eligible collection and the query."""
    df, counts = Counter(), {}
    for key, text in docs.items():
        counts[key] = grams(text)
        df.update(counts[key].keys())
    q = grams(query)
    df.update(q.keys())
    idf = {g: 1+math.log((2+len(docs))/(1+d)) for g, d in df.items()}

    def vector(bag):
        v = {g: n*idf[g] for g, n in bag.items()}
        length = math.sqrt(sum(x*x for x in v.values())) or 1
        return {g: x/length for g, x in v.items()}

    a = vector(q)
    pairs = [(key, sum(a.get(g, 0.)*v for g, v in vector(bag).items()))
             for key, bag in counts.items()]
    return sorted(pairs, key=lambda r: (-r[1], r[0]))[:k]


def stats(rows, fallback=(0., 0., 0., 0.)):
    if not rows:
        return list(fallback)
    values = []
    for field, denom in (("correct", "total"), ("rescues", "wrong"),
                         ("regressions", "right"), ("gain", None)):
        n = sum(r[denom] for r in rows) if denom else len(rows)
        values.append(sum(r[field] for r in rows)/n if n else fallback[len(values)])
    return values


def features(text, history, cfg):
    recent = stats(history[-cfg.history:])
    docs = {i: r["topic"] for i, r in enumerate(history)}
    hits = [(i, s) for i, s in nearest(text, docs, cfg.neighbors) if s > 0]
    local = stats([history[i] for i, _ in hits], recent)
    return recent + local + [sum(s for _, s in hits)/max(1, len(hits)), len(hits)/cfg.neighbors]


class MLP:
    """Small online regressor. Bias is the final column of each matrix."""
    def __init__(self, root, weights=None):
        gen = rng(root, "L2")
        self.weights = weights or [
            [[gen.uniform(-1, 1)/math.sqrt(m) for _ in range(m)] + [0.] for _ in range(n)]
            for m, n in ((10, 16), (16, 8), (8, 1))]

    def forward(self, x):
        need(len(x) == 10, "expected 10 state features")
        acts = [x]
        for i, layer in enumerate(self.weights):
            z = [sum(w*v for w, v in zip(row, acts[-1]+[1.], strict=True)) for row in layer]
            acts.append([max(0., v) for v in z] if i < 2 else z)
        return acts

    def learn(self, x, target, lr):
        a = self.forward(x)
        err = a[3][0]-target
        d = [2*err]
        for i in (2, 1, 0):
            w = self.weights[i]
            prev = [sum(row[j]*v for row, v in zip(w, d)) if act > 0 else 0.
                    for j, act in enumerate(a[i])]
            for row, v in zip(w, d):
                for j, f in enumerate(a[i]+[1.]):
                    row[j] -= lr*v*f
                    need(math.isfinite(row[j]), "nonfinite MLP parameter")
            d = prev
        return err**2


def select(cfg, t, public, cards, parent, history, mlp, policy):
    """public maps available ID to text. cards contains approved summaries only."""
    m, k = cfg.mentor, cfg.feedback
    ids = sorted(public)
    need(len(ids) >= k, "no room for a fresh group")

    def fresh(branch):
        random = rng(cfg.seed, t, branch, "fresh")
        center = random.choice(ids)
        others = {i: public[i] for i in ids if i != center}
        if m.level == "L0":
            neighbors = random.sample(list(others), k-1)
        else:
            neighbors = [i for i, _ in nearest(public[center], others, k-1)]
        return dict(center=center, origin="fresh", tasks=[center, *neighbors])

    plan = {"A": fresh("A"), "action": None}
    if m.level in ("L0", "L1") or not cards:
        plan["B"] = fresh("B")
        plan["decision"] = "fresh" if m.level in ("L0", "L1") else "cold_start"
    else:
        keys = sorted(cards)
        draws = rng(cfg.seed, t, "B", "defect")
        xs = {i: features(cards[i]["text"], history, m) for i in keys}
        if len(keys) == 1:
            choice, reason = keys[0], "forced"
        elif m.level == "L1-D":
            choice, reason = draws.choice(keys), "uniform_defect"
        elif m.level == "L2":
            values = {i: mlp.forward(xs[i])[-1][0] for i in keys}
            plan["predictions"] = values
            if not history or draws.random() < m.epsilon:
                choice, reason = draws.choice(keys), "epsilon"
            else:
                choice, reason = max(keys, key=lambda i: (values[i], seed(cfg.seed, t, i))), "mlp"
        else:
            request = dict(parent=parent, history=history[-m.history:],
                           cards=[dict(cards[i], features=xs[i]) for i in keys])
            action = policy.choose(request, seed(cfg.seed, t, "mentor"))
            need(type(action["index"]) is int and 0 <= action["index"] < len(keys),
                 "invalid Mentor choice")
            choice, reason = keys[action["index"]], "policy"
            plan["action"] = action
        plan["features"] = xs
        plan["cards"] = cards
        plan["decision"] = reason
        hits = nearest(cards[choice]["text"], public, k)
        plan["B"] = dict(center=choice, origin="defect", tasks=[i for i, _ in hits])
    plan["overlap"] = sorted(set(plan["A"]["tasks"]) & set(plan["B"]["tasks"]))
    return plan


def update(cfg, t, plan, rewards, mlp, pending, policy):
    """B is the only Mentor action. A contributes a baseline, never a policy sample."""
    m = cfg.mentor
    target = rewards["B"]["M"]
    signal = target - rewards["A"]["M"]
    record = dict(difference=signal, learned=False)
    if m.level == "L2" and plan["B"]["origin"] == "defect":
        x = plan["features"][plan["B"]["center"]]
        record.update(mse=mlp.learn(x, target, m.mlp_lr), learned=True)
    if m.level == "L4":
        if plan["action"] is not None:
            pending.append([plan["action"], signal])
        record["samples"] = len(pending)
        if t % m.window == 0 or t == cfg.rounds:
            if any(a != 0 for _, a in pending):
                step = policy.learn("mentor", [(x, a/len(pending)) for x, a in pending])
                record.update(learned=step["updated"], step=step)
            pending.clear()
    return record
