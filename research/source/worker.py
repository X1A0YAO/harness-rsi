"""One sealed v0.4 trajectory with four independent training tasks per round."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import traceback


HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parent / "dbbench-v04-pairing-repair-v1"))

from repair_runtime import RepairedEpisodes, RepairedHarness, load_repaired_roster
from schema_isolation import OLD
from four_math import available_families, cells, paired_rewards, solver_advantages
import check_db
from pilot_model import Budget, GateError, Model, append, policy, save_json
from pilot_run import Run, digest, mentor_prompt, parse_mentor, public_feedback, read, seed


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FourModel(Model):
    def solver_step(self, state, trajectories, rewards, width, audit):
        torch = self.torch
        advantages = [[float(x) for x in row] for row in solver_advantages(rewards)]
        audit.update(advantage=advantages, nonzero=sum(v != 0 for row in advantages for v in row), parity=[],
                     gradient_norm=0., delta=0., before=state["sha"], after=state["sha"], updated=False)
        if not audit["nonzero"]:
            return state
        self.select(state)
        optimizer = torch.optim.AdamW(self.params, lr=1e-4, weight_decay=0., foreach=False, fused=False)
        if state["optimizer"] is not None:
            optimizer.load_state_dict(state["optimizer"])
        optimizer.zero_grad(set_to_none=True)
        try:
            with self.request(None, width, False), self.roles.use("proposer", grad=True):
                for group, draws in zip(advantages, trajectories, strict=True):
                    for value, samples in zip(group, draws, strict=True):
                        if not value:
                            continue
                        for sample in samples:
                            row = policy.seal(sample, 0., state["sha"])
                            row.verify(state["sha"])
                            logp, stat = policy.aligned(self, row)
                            audit["parity"].append(stat)
                            objective = -logp.sum() * (value / 16)
                            if not bool(torch.isfinite(objective)):
                                raise GateError("nonfinite Solver objective")
                            self.add("backwards")
                            objective.backward()
                owned = {id(p) for p in self.params}
                if any(p.grad is not None for p in self.model.parameters() if id(p) not in owned):
                    raise GateError("gradient on frozen base")
                if not all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in self.params):
                    raise GateError("missing or nonfinite Solver gradient")
                audit["gradient_norm"] = float(torch.nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True))
                if audit["gradient_norm"] <= 0:
                    return state
                self.guard()
                self.budget.increment("updates")
                optimizer.step()
                new = self.capture(optimizer)
                delta = math.sqrt(sum(float((tensor-state["weights"][key]).square().sum()) for key,tensor in new["weights"].items()))
                if not math.isfinite(delta) or delta <= 0 or new["sha"] == state["sha"]:
                    raise GateError("invalid Solver update")
                audit.update(updated=True, delta=delta, after=new["sha"])
                return new
        finally:
            optimizer.zero_grad(set_to_none=True)


class FourRun(Run):
    def one_round(self, number, parent, solver, engineer, history, visits, guards):
        phase = f"r{number:02d}"
        folder = self.folder / phase
        folder.mkdir()
        eligible = available_families(self.data, visits)
        if not eligible:
            raise GateError("no sealed four-task block remains")
        messages = mentor_prompt(history)
        messages[0]["content"] += " Eligible families this round: " + ", ".join(eligible) + "."
        intent = self.model.sample(messages, seed(self.master, phase, "mentor"), f"{phase}/mentor", "mentor", self.width["mentor"])
        prior = history[-1]["family"] if history else None
        decision, fallback = parse_mentor(intent, prior, number)
        if decision["family"] not in eligible:
            decision, fallback = {"family": eligible[0], "reason": "fixed eligible-family fallback", "evidence": [], "prediction": None}, True
        family = decision["family"]
        j = visits[family]
        visits[family] += 1
        rows = self.data[family]
        tasks = rows["train"][4*j:4*j+4]
        ids = [row["index"] for row in tasks]
        assert len(ids) == len(set(ids)) == 4
        public_row, accept_row, dev_row = rows["feedback"][j], rows["acceptance"][j], rows["development"][j % len(rows["development"])]
        save_json(folder / "START.json", {"family": family, "eligible": eligible, "mentor": decision, "fallback": fallback,
                  "train_ids": ids, "feedback_id": public_row["index"], "acceptance_id": accept_row["index"],
                  "development_id": dev_row["index"], "parent": asdict(parent), "solver": solver["sha"], "engineer": engineer["sha"]})
        feedback, _ = self.episode(f"{phase}/public", public_row, family, parent, solver, seed(self.master, phase, "public"))
        public = public_feedback(public_row, feedback)
        edits = self.candidates(phase, engineer, parent, family, public)
        patches = [row[1] for row in edits]
        trajectories, groups, solver_slots = [], [], []
        for index, task in enumerate(tasks):
            scores, draws = [], []
            for slot in range(4):
                label = f"{phase}/T{index}/S{slot}"
                result, samples = self.episode(label, task, family, parent, solver,
                                               seed(self.master, phase, "train", index, slot))
                scores.append(int(result["correct"]))
                draws.append(samples)
                solver_slots.append(label)
            groups.append(scores)
            trajectories.append(draws)
        save_json(folder / "SEAL.json", {"solver_keys": solver_slots, "patches": patches, "train_ids": ids})
        baseline = [row[0] for row in groups]
        results = []
        for slot, (child, patch, _) in enumerate(edits):
            if patch["status"] == "noop":
                results.append(baseline.copy())
                continue
            if patch["status"] != "applied":
                results.append([0]*4)
                continue
            scores = []
            for index, task in enumerate(tasks):
                result, _ = self.episode(f"{phase}/T{index}/E{slot}", task, family, child, solver,
                                         seed(self.master, phase, "train", index, 0))
                scores.append(int(result["correct"]))
            results.append(scores)
        rewards = [float(v) for v in paired_rewards(baseline, results)]
        paired = cells(ids, baseline, results, patches)
        save_json(folder / "SCORES.json", {"solver_groups": groups, "engineer": rewards, "pairs": paired})
        new_parent, accepted, acceptance = parent, None, []
        eligible_edits = [k for k in range(4) if patches[k]["status"] == "applied" and rewards[k] > 0]
        if eligible_edits:
            k = max(eligible_edits, key=lambda i: (rewards[i], -i))
            child = edits[k][0]
            for i, (scope, row) in enumerate([(family, accept_row), *guards]):
                rng = seed(self.master, phase, "accept", scope, row["index"])
                a, _ = self.episode(f"{phase}/accept{i}-parent", row, scope, parent, solver, rng)
                b, _ = self.episode(f"{phase}/accept{i}-child", row, scope, child, solver, rng)
                acceptance.append({"index": row["index"], "family": scope, "parent": int(a["correct"]),
                                   "child": int(b["correct"]), "old_guard": i > 0})
            if acceptance[0]["parent"] == 0 and all(x["child"] for x in acceptance):
                new_parent, accepted = child, k
        s, e = {}, {}
        try:
            next_s = self.model.solver_step(solver, trajectories, groups, self.width["solver"], s)
            next_e = self.model.gradient(engineer, [[a[2]] for a in edits], rewards, self.width["engineer"], e)
        finally:
            save_json(folder / "UPDATES.json", {"solver": s, "engineer": e})
        self.model.checkpoint(folder / "checkpoint", next_s, next_e)
        scores, cached = {}, {}
        rng = seed(self.master, phase, "development", dev_row["index"])
        for arm, state, program in (("00", solver, parent), ("10", next_s, parent),
                                    ("01", solver, new_parent), ("11", next_s, new_parent)):
            key = state["sha"], digest(asdict(program))
            if key not in cached:
                result, _ = self.episode(f"{phase}/dev{arm}", dev_row, family, program, state, rng)
                cached[key] = int(result["correct"])
            scores[arm] = cached[key]
        if accepted is not None:
            guards.append((family, accept_row))
        contributions = {"solver": scores["10"]-scores["00"], "harness": scores["01"]-scores["00"],
                         "interaction": scores["11"]-scores["10"]-scores["01"]+scores["00"]}
        record = {"round": number, "family": family, "train_ids": ids, "mentor": decision, "mentor_fallback": fallback,
                  "solver_groups": groups, "engineer_rewards": rewards, "parent_trajectories": 16,
                  "actual_child_trajectories": 4*sum(p["status"] == "applied" for p in patches), "pairs": paired,
                  "rescue_union": sorted({q for pair in paired for q in pair["rescued"]}),
                  "regression_union": sorted({q for pair in paired for q in pair["regressed"]}),
                  "solver_update": s, "engineer_update": e, "accepted": accepted, "acceptance": acceptance,
                  "retained": asdict(new_parent), "parent_sha": digest(asdict(parent)), "retained_sha": digest(asdict(new_parent)),
                  "measures": scores, "contributions": contributions, "cost": self.budget.receipt()}
        save_json(folder / "COMMITTED.json", record)
        append(self.folder / "ROUNDS.jsonl", record)
        self.rounds.append(record)
        history.append({"id": f"{phase}/public", "family": family, "public_status": public["status"],
                        "public_trace_tail": public["latest_public_trace"][-175:], "solver_success_over_16": sum(map(sum, groups)),
                        "all_zero_solver_advantage_groups": sum(len(set(r)) == 1 for r in groups),
                        "applied_patches_over_4": sum(p["status"] == "applied" for p in patches),
                        "inherited": accepted is not None, "contributions": contributions,
                        "solver_updated": s["updated"], "engineer_updated": e["updated"]})
        print(f"ROUND {number} {family} tasks={ids} solver={sum(map(sum, groups))}/16 E={rewards} accepted={accepted}", flush=True)
        return new_parent, next_s, next_e


def main(mysql):
    contract_path = HOME / "GPU_CONTRACT.json"
    contract = read(contract_path)
    ledger = [json.loads(line) for line in (HOME / "LEDGER.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    if (contract["status"], contract["seed"], contract["rounds"], contract["train_tasks_per_round"]) != ("accepted",42,20,4):
        raise GateError("missing accepted four-task scope")
    if not any(r.get("event") == "experiment-contract-accepted" and r.get("sha256") == sha(contract_path) for r in ledger):
        raise GateError("missing ledger acceptance")
    for path, expected in contract["hashes"].items():
        if sha(HOME/path) != expected:
            raise GateError(f"frozen source changed: {path}")
    folder = HOME / "execution"
    folder.mkdir()
    budget = Budget(folder, contract["limits"])
    outcome = {"status": "stop", "stage": "opening"}
    model, run = None, None
    try:
        data = load_repaired_roster(HOME / "FROZEN_TASK_IDS_FOUR.json")
        grader, init = check_db.official_code()
        check_db.ROOT = HOME
        with tempfile.TemporaryDirectory(prefix="dbbench-four-live-", dir=mysql) as tmp, check_db.server(mysql, Path(tmp)) as socket:
            outcome["stage"] = "model_load"
            model = FourModel(folder, {**contract["limits"], "prompt_tokens": contract["prompt_tokens"]}, budget)
            solver, engineer = model.attach_roles(42)
            if read(OLD / "gpu-v04-run1/checkpoint-00/IDENTITY.json") != {"solver": solver["sha"], "engineer": engineer["sha"]}:
                raise GateError("round-zero LoRA identities changed")
            model.checkpoint(folder / "checkpoint-00", solver, engineer)
            run = FourRun(folder, contract, budget, model, RepairedEpisodes(socket, grader, init, budget), data)
            initial = parent = RepairedHarness()
            initial_solver = solver
            outcome["stage"] = "gpu_preflight"
            run.preflight(parent, solver, engineer)
            budget.started_training = True
            outcome["stage"] = "training"
            history, visits, guards = [], defaultdict(int), []
            for n in range(1,21):
                parent, solver, engineer = run.one_round(n, parent, solver, engineer, history, visits, guards)
            outcome["stage"] = "sealed_final"
            outcome["final"] = run.final(initial, parent, initial_solver, solver)
            outcome.update(status="complete", stage="done")
    except BaseException as error:
        outcome.update(error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        print(outcome["traceback"], flush=True)
    finally:
        outcome.update(cost=budget.receipt(), rounds_completed=len(run.rounds) if run is not None else 0)
        if model is not None:
            outcome["peak_gpu_mib"] = model.torch.cuda.max_memory_allocated()/1024**2
        save_json(folder / "EXIT.json", outcome)
    return 0 if outcome["status"] == "complete" else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mysql_home", type=Path)
    args = parser.parse_args()
    raise SystemExit(main(args.mysql_home.resolve(strict=True)))
