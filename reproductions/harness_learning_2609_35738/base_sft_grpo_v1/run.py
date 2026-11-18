"""One bounded local run. Training finishes and checkpoints are sealed before test access."""
import dataclasses
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "adapted_grpo_rloo_v1"
sys.path.insert(0, str(PREVIOUS))
from common import ROOT, UP, append, digest, dump, read, sha
from teacher_prompt import build

def checkpoint(engine, output, name, optimizer=None):
    path = output / name
    path.mkdir()
    engine.model.save_pretrained(path, safe_serialization=True)
    if optimizer is not None:
        engine.torch.save(optimizer.state_dict(), path / "optimizer.pt")
    receipt = {"adapter_sha256": engine.adapter_sha(),
               "files": {p.name: sha(p) for p in path.iterdir() if p.is_file()}}
    dump(path / "IDENTITY.json", receipt)
    return receipt

def restore(engine, path, receipt):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    for name, expected in receipt["files"].items():
        if sha(path / name) != expected:
            raise RuntimeError("Checkpoint file changed")
    set_peft_model_state_dict(engine.model, load_file(path / "adapter_model.safetensors"))
    engine.roles.freeze()
    if engine.adapter_sha() != receipt["adapter_sha256"]:
        raise RuntimeError("Checkpoint reload mismatch")

def run(engine, output, config, seal):
    from executor import evaluate
    from experiment import messages, realise
    from he_rl.reward.episode import ladder_reward
    from train_group import Rollout, GroupTrainer
    from sft import encode, step

    parent = (UP / "harness_evolve/seeds/reasoning_gym_baseline.py").read_text()
    (output / "seed.py").write_text(parent)
    data = read(HERE / "TRAIN_DATA.json")

    def score(code, purpose, key):
        group = data[purpose]
        return evaluate(code, group["family"], group["entries"], engine, output, key, 420001)

    def assess(text, purpose, key):
        (output / f"{key}_proposal.txt").write_text(text, encoding="utf-8")
        parsed, status, detail = realise(text, parent)
        if parsed.candidate_code is not None:
            (output / f"{key}_candidate.py").write_text(parsed.candidate_code, encoding="utf-8")
        metrics = score(parsed.candidate_code, purpose, key) if status == "ok" else {
            "status": status, "solver_score": 0., "n_err": 0, "n_total": 0, "per_item": [], "successes": 0}
        reward = ladder_reward(metrics["status"], metrics["solver_score"],
                               n_total=metrics["n_total"], n_err=metrics["n_err"])
        row = {"key": key, "source_sha256": digest(parsed.candidate_code), "manifest": parsed.manifest,
               "explicit_noop": parsed.explicit_noop, "parse_errors": parsed.errors,
               "static_detail": detail, "evaluation": metrics, "reward": reward}
        dump(output / f"{key}_candidate.json", row)
        return row

    base = checkpoint(engine, output, "base")
    sft_prompt = read(HERE / "TEACHER_PROMPT.json")
    if sft_prompt != build():
        raise RuntimeError("Teacher input is not the fixed public training feedback")
    teacher = read(HERE / "teacher/TEACHER.json")
    if teacher["model"] != "glm-5.3" or teacher["attempted"] > 2 or not teacher["cleanup_confirmed"]:
        raise RuntimeError("Teacher provenance or budget mismatch")
    dump(output / "TEACHER_RECEIPT.json", {"model": teacher["model"],
         "sha256": sha(HERE / "teacher/TEACHER.json"), "attempted": teacher["attempted"]})
    dump(output / "SFT_PROMPT.json", sft_prompt)
    parent_score = score(parent, "sft_screen", "sft_parent")["solver_score"]
    threshold = max(parent_score + .08, .40)
    demos, screening, seen = [], [], set()
    for candidate in teacher["rows"]:
        index, reply = candidate["index"], candidate["reply"]
        if not reply:
            screening.append({"key": f"demo_{index}", "accepted": False, "status": candidate["status"]})
            continue
        row = assess(reply, "sft_screen", f"demo_{index}")
        metrics = row["evaluation"]
        accepted = (metrics["status"] == "ok" and metrics["n_err"] == 0 and
                    metrics["solver_score"] >= threshold and not row["explicit_noop"] and
                    row["source_sha256"] not in seen)
        reason = None
        if accepted:
            try:
                prefix, completion = encode(engine.tok, sft_prompt, reply, config["caps"]["prompt_tokens"],
                                            config["caps"]["proposer_new_tokens"])
            except ValueError as exc:
                accepted, reason = False, str(exc)
        screening.append({"key": row["key"], "accepted": accepted, "score": metrics["solver_score"],
                          "threshold": threshold, "parent_score": parent_score, "reason": reason})
        if accepted:
            demos.append({"key": row["key"], "prompt": sft_prompt, "assistant": reply,
                          "prefix_ids": prefix, "completion_ids": completion})
            seen.add(row["source_sha256"])
    dump(output / "SFT_SCREENING.json", screening)
    dump(output / "SFT_CORPUS.json", demos)
    checkpoints = {"base": base}
    if demos:
        optimizer = engine.optimizer()
        optimizer.param_groups[0]["lr"] = config["sft_lr"]
        for epoch in range(config["sft_epochs"]):
            for demo in demos:
                report = step(engine, optimizer, demo["prefix_ids"], demo["completion_ids"])
                append(output / "SFT_STEPS.jsonl", dict(report, epoch=epoch+1, demonstration=demo["key"]))
        checkpoints["sft"] = checkpoint(engine, output, "sft", optimizer)
        restore(engine, output / "sft", checkpoints["sft"])
        del optimizer
        rl_feedback = score(parent, "rl_feedback", "rl_feedback")
        rl_prompt = messages("maze", parent, rl_feedback, data["rl_feedback"]["entries"])
        rollouts = []
        for index in range(config["K"]):
            key = f"grpo_train_{index}"
            generation = engine.generate(rl_prompt, "proposer", 4242 + index, key)
            reward = assess(generation["text"], "rl_score", key)["reward"]
            rollout = Rollout(generation["prompt_ids"], generation["completion_ids"],
                generation["supports"], generation["old_logps"], reward, generation["parameter_sha256"],
                generation["truncated"], policy_context_sha256=engine.context_sha).seal()
            rollouts.append(rollout)
            append(output / "GRPO_ROLLOUTS.jsonl", dataclasses.asdict(rollout))
        optimizer = engine.optimizer()
        trainer = GroupTrainer(engine.model, engine.roles, optimizer, context_sha=engine.context_sha,
            hooks={name: lambda k=counter: engine.add(k) for name, counter in
                   (("teacher", "teacher_forwards"), ("backward", "backwards"), ("update", "updates"))})
        training = trainer.update(rollouts, "grpo")
        dump(output / "GRPO_TRAINING.json", training)
        checkpoints["grpo"] = checkpoint(engine, output, "grpo", optimizer)
        del optimizer
    dump(output / "TRAINING_SEALED.json", checkpoints)
    # Test bytes and labels are opened only here. Training state is already immutable on disk.
    if sha(HERE / "TEST_DATA.json") != seal["files"]["TEST_DATA.json"]:
        raise RuntimeError("Independent test changed after freeze")
    data["test"] = read(HERE / "TEST_DATA.json")
    feedback = score(parent, "eval_feedback", "eval_feedback")
    prompt = messages("count_primes", parent, feedback, data["eval_feedback"]["entries"])
    dump(output / "EVAL_PROMPT.json", prompt)
    seed_result = score(parent, "test", "seed_test")
    results = {}
    for name, receipt in checkpoints.items():
        restore(engine, output / name, receipt)
        results[name] = []
        for index, seed in enumerate(config["eval_seeds"]):
            key = f"{name}_test_{index}"
            generation = engine.generate(prompt, "proposer", seed, key)
            results[name].append(assess(generation["text"], "test", key))
    return {"sft_screening": screening, "checkpoints": checkpoints, "seed_test": seed_result,
            "proposers": results, "final": engine.final()}

def main():
    output = HERE / "execution"
    output.mkdir()
    engine = None
    try:
        seal = read(HERE / "SEAL.json")
        for name, expected in seal["files"].items():
            if name != "TEST_DATA.json" and sha(HERE / name) != expected:
                raise RuntimeError(f"Source or input changed: {name}")
        previous_seal = PREVIOUS / "IMPLEMENTATION_v2.json"
        if sha(previous_seal) != seal["previous_seal_sha256"]:
            raise RuntimeError("Previous seal changed")
        if sha(PREVIOUS/"real_execution/feedback_maze_scores.json") != seal["sft_feedback_trace_sha256"]:
            raise RuntimeError("Prior feedback trace changed")
        dependencies = read(previous_seal)
        for anchor, files in ((PREVIOUS, dependencies["source_sha256"]), (ROOT, dependencies["external_source_sha256"])):
            for name, expected in files.items():
                if sha(anchor / name) != expected:
                    raise RuntimeError(f"Frozen dependency changed: {name}")
        config = read(HERE / "CONFIG.json")
        os.environ.update(config["prompt_environment"])
        from runtime import Engine
        engine = Engine(output, config)
        result = run(engine, output, config, seal)
        dump(output / "RESULTS.json", result)
    except BaseException as exc:
        dump(output / "FAILURE.json", {"error": repr(exc), "traceback": traceback.format_exc(),
                                      "counts": engine.count if engine is not None else None})
        raise

if __name__ == "__main__":
    main()

