"""Run one fixed four-sample comparison using the previous Base evaluation surface."""
import json
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADAPTED = HERE.parent / "adapted_grpo_rloo_v1"
PREVIOUS = HERE.parent / "base_sft_grpo_v1"
sys.path.insert(0, str(ADAPTED))
from common import ROOT, UP, digest, dump, read, sha

SEEDS = (4251, 4252, 4253, 4254)
SOLVER_SEED = 420001
WALL_SECONDS = 1200
INPUTS = (PREVIOUS / "execution/EVAL_PROMPT.json", PREVIOUS / "TRAIN_DATA.json",
          PREVIOUS / "TEST_DATA.json", PREVIOUS / "execution/base/IDENTITY.json",
          PREVIOUS / "SEAL.json", ADAPTED / "IMPLEMENTATION_v2.json",
          ADAPTED / "CONFIG.json", Path(__file__).resolve())

def inputs():
    seal = read(PREVIOUS / "SEAL.json")
    for name in ("TRAIN_DATA.json", "TEST_DATA.json"):
        if sha(PREVIOUS / name) != seal["files"][name]:
            raise RuntimeError("Prior dataset identity mismatch")
    reference = read(ADAPTED / "IMPLEMENTATION_v2.json")
    for anchor, index in ((ADAPTED, "source_sha256"), (ROOT, "external_source_sha256")):
        for name, expected in reference[index].items():
            if sha(anchor / name) != expected:
                raise RuntimeError(f"Previously validated source changed: {name}")
    config = read(ADAPTED / "CONFIG.json")
    config["caps"].update(wall_seconds=WALL_SECONDS, proposer_requests=4,
                          solver_requests=18, task_executions=10, new_tokens=9984,
                          teacher_forwards=0, backwards=0, updates=0)
    config.update(kind="BASE_FOUR_PATCHES_ZERO_UPDATE", methods=[], groups_per_method=0,
                  K=4, proposer_seeds=list(SEEDS), executor_seed=SOLVER_SEED)
    config.pop("data_sha256", None)
    config.pop("plan_sha256", None)
    data = read(PREVIOUS / "TEST_DATA.json")
    prompt = read(PREVIOUS / "execution/EVAL_PROMPT.json")
    feedback = read(PREVIOUS / "TRAIN_DATA.json")["eval_feedback"]
    if len(data["entries"]) != 2 or data["family"] != feedback["family"]:
        raise RuntimeError("Independent scoring slice differs from prior design")
    questions = [r["question"] for r in data["entries"]]
    if len(set(questions)) != len(questions) or set(questions) & {r["question"] for r in feedback["entries"]}:
        raise RuntimeError("Feedback and scoring sets overlap")
    if any(q in m["content"] for q in questions for m in prompt):
        raise RuntimeError("Scoring question in Proposer prompt")
    return config, data, prompt

def run(out, config, data, prompt):
    from executor import evaluate
    from experiment import realise
    from he_rl.reward.episode import ladder_reward
    from runtime import Engine
    from semantic_audit import normalized

    os.environ.update(config["prompt_environment"])
    parent = (UP / "harness_evolve/seeds/reasoning_gym_baseline.py").read_text()
    (out / "seed.py").write_text(parent, encoding="utf-8")
    engine = Engine(out, config)
    initial = engine.adapter_sha()
    if initial != read(PREVIOUS / "execution/base/IDENTITY.json")["adapter_sha256"]:
        raise RuntimeError("Base Proposer differs from the previous evaluation")
    family = data["family"]
    entries = data["entries"]

    def score(source, key):
        return evaluate(source, family, entries, engine, out, key, SOLVER_SEED)

    def trial(key, i):
        entry = read(out / f"{key}_{i}.json")
        requests = [e for e in entry["events"] if e["kind"] == "solver"]
        verdict = entry["verdict"]
        return {"requests": requests, "answer": verdict.get("result", {}).get("answer"),
                "trace": verdict.get("result", {}).get("traces"), "status": verdict["status"]}

    seed = score(parent, "seed")
    baseline_scores = [r["score"] for r in seed["per_item"]]
    baseline_trials = [trial("seed", i) for i in range(len(entries))]
    candidates = []
    for i, random_seed in enumerate(SEEDS):
        key = f"candidate_{i+1}"
        gen = engine.generate(prompt, "proposer", random_seed, key)
        patch, status, detail = realise(gen["text"], parent)
        source = patch.candidate_code
        if source is not None:
            (out / f"{key}.py").write_text(source, encoding="utf-8")
        paired = []
        if status == "ok":
            metrics = score(source, key)
            for j, score_row in enumerate(metrics["per_item"]):
                base_trial = baseline_trials[j]
                obs = trial(key, j)
                paired.append({"index": j, "score": score_row["score"], "seed_score": baseline_scores[j],
                               "trial_status": obs["status"], "seed_solver_calls": len(base_trial["requests"]),
                               "solver_calls": len(obs["requests"]),
                               "solver_requests_changed": obs["requests"] != base_trial["requests"],
                               "answer_changed": obs["answer"] != base_trial["answer"],
                               "harness_trace_changed": obs["trace"] != base_trial["trace"]})
        else:
            metrics = {"status": status, "solver_score": 0.0, "n_total": 0, "n_err": 0, "successes": 0}
        reward = ladder_reward(metrics["status"], metrics["solver_score"],
                               n_total=metrics["n_total"], n_err=metrics["n_err"])
        same_reachable = normalized(source) == normalized(parent) if status == "ok" else None
        row = {"key": key, "proposer_seed": random_seed, "generated_tokens": len(gen["completion_ids"]),
               "truncated": gen["truncated"], "parse_status": patch.status, "static_status": status,
               "patches": patch.n_blocks, "explicit_noop": patch.explicit_noop, "parse_errors": patch.errors,
               "static_detail": detail, "manifest": patch.manifest, "source_changed": source != parent if source else None,
               "reachable_ast_changed": not same_reachable if same_reachable is not None else None,
               "reply_sha256": digest(gen["text"]), "candidate_source_sha256": digest(source) if source else None,
               "paired_trials": paired, "metrics": metrics, "official_reward": reward,
               "rescued": sum(x["seed_score"] < 1 and x["score"] == 1 for x in paired) if paired else None,
               "regressed": sum(x["seed_score"] == 1 and x["score"] < 1 for x in paired) if paired else None,
               "score_delta": metrics["solver_score"] - seed["solver_score"] if paired else None}
        dump(out / f"{key}_result.json", row)
        candidates.append(row)
    final = engine.final()
    if engine.adapter_sha() != initial or final["counts"]["updates"] or len(candidates) != 4:
        raise RuntimeError("Zero-update contract failed")
    dump(out / "RESULTS.json", {"seed": seed, "candidates": candidates, "final": final,
                               "base_adapter_sha256": initial, "external_requests": 0})

def main():
    config, data, prompt = inputs()
    if len(sys.argv) == 2 and sys.argv[1] == "--cpu-check":
        count = len(data["entries"])
        assert len(set(SEEDS)) == 4
        assert config["caps"]["task_executions"] == count * (len(SEEDS) + 1)
        assert config["caps"]["solver_requests"] == count * (1 + 2 * len(SEEDS))
        print("PASS: upstream source hashes, prior Base settings, disjoint feedback and scoring, four separate sampler seeds, resource ceilings.")
        return
    if len(sys.argv) != 1:
        raise ValueError("Unknown launch argument")
    out = HERE / "execution"
    out.mkdir()
    try:
        dump(out / "INPUTS.json", {"files": {str(p.relative_to(ROOT)): sha(p) for p in INPUTS},
                                 "feedback_and_scoring_disjoint": True})
        dump(out / "CONFIG.json", config)
        dump(out / "SCORING_DATA.json", data)
        dump(out / "PROMPT.json", prompt)
        run(out, config, data, prompt)
    except BaseException as exc:
        dump(out / "FAILURE.json", {"error": repr(exc), "traceback": traceback.format_exc()})
        raise

if __name__ == "__main__":
    main()

