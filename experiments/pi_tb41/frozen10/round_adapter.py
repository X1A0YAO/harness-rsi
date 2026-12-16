"""A shared, synchronous, two-seal loop for all experimental conditions."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import difflib
import time

from pi_rsi import mentor
from pi_rsi.backend import Episodes as Original, apply_edits
class Episodes(Original):
    def run(self,files,task,random_seed,phase,slot):
        if slot=="parent" and phase=="feedback" and task.id in self.judge.missing:
            r=self.judge.missing[task.id]
            self.event(dict(task=task.id,seed=random_seed,phase=phase,slot=slot,event="infra_missing",result=r))
            self.calls+=r['calls'];self.tokens+=r['tokens'];self.inputs+=r['input_tokens'];self.n+=1
            return dict(ok=None,seed=random_seed,trace=r["trace"],source=r["source"])
        if phase=="score" and slot!="parent":
            r=self.judge.run(files,task,random_seed)
            if r["status"]=="infrastructure_missing":
                self.event(dict(task=task.id,seed=random_seed,phase=phase,slot=slot,event="infra_missing",result=r))
                self.calls+=r["calls"];self.tokens+=r["tokens"];self.inputs+=r["input_tokens"];self.n+=1
                return dict(ok=None,seed=random_seed,source=r["source"])
            return self.record_child(r,files,task,random_seed,phase,slot)
        return super().run(files,task,random_seed,phase,slot)

    def record_child(self,r,files,task,random_seed,phase,slot):
        from types import SimpleNamespace
        orig=self.judge
        try:
            self.judge=SimpleNamespace(run=lambda *args:r)
            return super().run(files,task,random_seed,phase,slot)
        finally:
            self.judge=orig

from pi_rsi.config import digest, need, read, rng, save, seed
from pi_rsi.selection import Pool, compare, inherit, settle


def diff(before, after):
    return "".join(line for path in sorted(before) for line in difflib.unified_diff(
        before[path].splitlines(True), after[path].splitlines(True),
        fromfile="a/"+path, tofile="b/"+path))


def history_row(t, plan, data, table, kept, patch):
    parent = table["parent"]
    scored = [v for k, v in table.items() if k != "parent"]
    # The parent can cover both branches. Count only pairs actually evaluated.
    pairs = [(parent[q]["ok"], row["ok"]) for r in scored for q, row in r.items()]
    gains = [after-before for before, after in pairs]
    right = sum(before for before, _ in pairs)
    correct = sum(p["ok"] for p in parent.values())
    return dict(round=t, correct=correct, total=len(parent),
                right=right, wrong=len(pairs)-right,
                rescues=gains.count(1), regressions=gains.count(-1), gain=kept.delta if kept else 0.,
                topic=" ".join(data[q].text[:160] for b in ("A", "B") for q in plan[b]["tasks"]),
                change=patch[:700], winner=kept.key if kept else None)


def score_group(cfg, t, branch, parent, proposals, table, sources, play, tasks):
    baseline = {q: table["parent"][q] for q in tasks if q in table["parent"]}
    candidates = []
    for key, reply in proposals[branch].items():
        try:
            program, diagnosis = apply_edits(parent, reply)
        except ValueError as exc:
            candidates.append(compare(key, None, {}, {}, cfg.engineer.penalty, str(exc),
                                      cfg.engineer.invalid_penalty))
            continue
        sources[key] = program
        reply["diagnosis"] = diagnosis
        results = play(program, key, baseline)
        if results is not None:
            table[key] = results
        if results is not None and program!=parent and len(results)!=len(tasks):
            save(play.folder/(key+".partial.json"),dict(results=results,reason="missing pair; unknown complete reward"))
            from pi_rsi.selection import Candidate
            c=compare(key,digest(program),{q:baseline[q] for q in results},results,cfg.engineer.penalty) if results else Candidate(key,digest(program),None,[],[],False,None,None)
            c.reward=c.delta=None
            c.error="infrastructure_missing"
            candidates.append(c)
            continue
        candidates.append(compare(key, digest(program), baseline, results,
                                  cfg.engineer.penalty,
                                  "invalid_program" if results is None else None,
                                  cfg.engineer.invalid_penalty))
    if any(c.reward is None for c in candidates):
        for c in candidates:c.advantage=None
        from pi_rsi.config import seed
        winner=max((c for c in candidates if c.eligible),key=lambda c:(c.delta,seed(cfg.seed,t,"branch",c.key)),default=None)
        return candidates,winner,dict(H=None,E=None,M=None)
    winner, r = settle(candidates, cfg, t)
    return candidates, winner, r


def engineer_step(cfg, groups, proposals, policy):
    # Loss = mean of the two separate group losses, including non-inherited samples.
    if not cfg.engineer.trainable:return dict(updated=False,reason="frozen")
    weighted = [(proposals[b][c.key], c.advantage/(2*len(groups[b])))
                for b in ("A", "B") for c in groups[b]]
    if not cfg.engineer.trainable:
        return dict(updated=False, reason="frozen")
    if not any(w for _, w in weighted):
        return dict(updated=False, reason="zero_advantage")
    return policy.learn("engineer", weighted)


def run_round(cfg, t, data, parent, policy, judge, state, folder, *, development_plan=None):
    start = time.monotonic()
    pool = Pool(cfg, state["cards"])
    history = state["history"]
    mlp = mentor.MLP(cfg.seed, state["mlp"])
    episodes = Episodes(cfg, judge, folder)
    fresh = {i: d.text for i, d in data.items() if d.split == "public" and i not in state["used"]}
    if development_plan is not None:
        need(len(data)==66 and all(d.split=="public" for d in data.values())
             and cfg.mentor.level=="L1" and not cfg.engineer.trainable and not cfg.hidden_scoring
             and cfg.rounds==10 and cfg.harness.mode=="recursive" and cfg.task_pool.mode=="P2",
             "bad development schedule")
        fresh = {i:d.text for i,d in data.items()}
    hidden = []
    if cfg.hidden_scoring:
        exams = sorted(i for i, d in data.items() if d.split == "score")
        rng(cfg.seed, "hidden").shuffle(exams)
        hidden = exams[(t-1)*cfg.scoring:t*cfg.scoring]
        need(len(hidden) == cfg.scoring, "score split exhausted")
    cards = {q: dict(v, text=data[q].text) for q, v in pool.cards.items()}
    plan = development_plan or mentor.select(cfg, t, fresh, cards, parent, history, mlp, policy)
    save(folder/"plan.json", plan)
    save(folder/"parent.json", parent)

    def batch(program, key, tasks, phase, paired=None):
        rows = {}
        for q in tasks:
            task_seed = paired[q]["seed"] if paired is not None else seed(cfg.seed, t, phase, q)
            val = episodes.run(program, data[q], task_seed, phase, key)
            if val is None:
                return None
            if phase=="score" and val["ok"] is None:continue
            rows[q] = val
        return rows

    proposals, traces = {}, {}
    for b in ("A", "B"):
        tasks = plan[b]["tasks"]
        need(len(tasks) == len(set(tasks)) == cfg.feedback and all(q in fresh for q in tasks),
             "invalid feedback plan")
        # A and B may share a question. Both see the exact same parent attempt.
        traces.update(batch(parent, "parent", [q for q in tasks if q not in traces], "feedback"))
        feedback = [dict(text=fresh[q], ok=traces[q]["ok"], trace=traces[q]["trace"]) for q in tasks]
        request = dict(source=parent, feedback=feedback, history=history[-cfg.mentor.history:])
        save(folder/f"input-{b}.json", request)
        proposals[b] = {}
        for i in range(cfg.engineer.candidates):
            key = b+str(i+1)
            reply = policy.propose(request, seed(cfg.seed, t, b, i, "generate"))
            save(folder/f"{key}.json", reply)
            proposals[b][key] = reply
    save(folder/"sealed.json", dict(hash=digest(proposals), count=2*cfg.engineer.candidates))

    def score(files, slot, baseline, phase="score"):
        if files == parent:
            return baseline
        return batch(files, slot, baseline.keys(), phase, paired=baseline)

    score.folder=folder
    feedback_parent = {q: {k: v for k, v in r.items() if k != "trace"} for q, r in traces.items() if r["ok"] is not None}
    table = {"parent": batch(parent, "parent", hidden, "score") if cfg.hidden_scoring else feedback_parent}
    reward_ids = {b: hidden if cfg.hidden_scoring else plan[b]["tasks"] for b in ("A", "B")}
    groups, finalists, rewards, sources = {}, [], {}, {}
    for b in ("A", "B"):
        groups[b], representative, rewards[b] = score_group(
            cfg, t, b, parent, proposals, table, sources, score, reward_ids[b])
        if representative:
            finalists.append(representative)
    save(folder/"programs.json", sources)
    save(folder/"scores.json", table)

    # The pool always draws from public feedback. In the optional hidden arm,
    # replay valid candidates on their own feedback solely to measure disagreement.
    feedback_table = table
    if cfg.hidden_scoring:
        feedback_table = {"parent": feedback_parent}
        if cfg.task_pool.mode == "P2":
            for b, group in groups.items():
                baseline = {q: feedback_parent[q] for q in plan[b]["tasks"]}
                for c in group:
                    if c.error:
                        continue
                    result = score(sources[c.key], c.key, baseline, "pool_feedback")
                    if result is not None:
                        feedback_table[c.key] = result
            save(folder/"feedback_scores.json", feedback_table)

    # Only the old snapshot may arbitrate. No feedback from these checks enters either loss.
    checks = {}
    check_ids = pool.draw(t) if finalists else []
    if check_ids:
        checks["parent"] = batch(parent, "parent", check_ids, "check")
        valid = []
        for c in finalists:
            result = batch(sources[c.key], c.key, check_ids, "check")
            if result is not None:
                checks[c.key] = result
                valid.append(c)
        finalists = valid
    save(folder/"checks.json", checks)
    kept, reason = inherit(finalists, checks, cfg.seed, t)
    program = sources[kept.key] if kept else parent
    save(folder/"retained.json", program)
    patch = diff(parent, program)
    (folder/"retained.diff").write_text(patch, encoding="utf8")
    pool.refresh(t, data, feedback_table, checks)
    state["cards"] = pool.cards
    state["used"] = sorted(set(state["used"]+plan["A"]["tasks"]+plan["B"]["tasks"]))
    history.append(history_row(t, plan, data, table, kept, patch))
    train = engineer_step(cfg, groups, proposals, policy)
    guidance = mentor.update(cfg, t, plan, rewards, mlp, state["pending"], policy) if all(x["M"] is not None for x in rewards.values()) else dict(difference=None,learned=False)
    if cfg.mentor.level == "L2":
        state["mlp"] = mlp.weights
    replies = [x for slots in proposals.values() for x in slots.values()]
    if plan["action"]:
        replies.append(plan["action"])
    report = dict(round=t, parent=digest(parent), retained=digest(program),
                  reward_source="hidden" if cfg.hidden_scoring else "feedback", reward_ids=reward_ids,
                  parent_correct={b: sum(table["parent"][q]["ok"] for q in ids if q in table["parent"])
                                  for b, ids in reward_ids.items()},
                  missing_feedback=sorted(judge.missing), parent_n={b:sum(q in table["parent"] for q in ids) for b,ids in reward_ids.items()},
                  selected=kept.key if kept else None, reason=reason, cards=len(pool.cards),
                  mentor_decision=plan["decision"], overlap=plan["overlap"],
                  candidates=[asdict(c) for group in groups.values() for c in group],
                  finalists=[c.key for c in finalists], check_ids=check_ids,
                  check_correct={k: sum(v["ok"] for v in qs.values()) for k, qs in checks.items()},
                  reward=rewards, engineer=train, mentor=guidance, tasks=episodes.n,
                  solver_calls=episodes.calls, solver_tokens=episodes.tokens,
                  solver_input_tokens=episodes.inputs,
                  policy_input_tokens=sum(len(x.get("prompt_ids", [])) for x in replies),
                  policy_output_tokens=sum(len(x.get("response_ids", [])) for x in replies),
                  seconds=time.monotonic()-start)
    return program, report


