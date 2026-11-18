"""Freeze purpose-separated Reasoning Gym data and record code identities."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "adapted_grpo_rloo_v1"
sys.path.insert(0, str(PREVIOUS))
from common import UP, digest, dump, read, sha

SLICES = {
    "sft_screen": ("maze", 2026112001),
    "rl_feedback": ("maze", 20261120101),
    "rl_score": ("maze", 20261120201),
    "eval_feedback": ("count_primes", 20261121101),
    "test": ("count_primes", 20261121201),
}

def main():
    import reasoning_gym
    from harness_evolve.utils import rg_patches
    rg_patches.apply()
    previous_data = read(PREVIOUS / "DATA.json")
    seen = {digest(row["question"]) for family in previous_data.values()
            for group in family.values() for row in group["entries"]}
    data = {}
    for purpose, (family, seed) in SLICES.items():
        ds = reasoning_gym.create_dataset(family, seed=seed, size=2)
        entries = [ds[i] for i in range(2)]
        for entry in entries:
            key = digest(entry["question"])
            if key in seen:
                raise RuntimeError(f"Duplicate question in {purpose}")
            seen.add(key)
        data[purpose] = {"family": family, "seed": seed, "entries": entries,
                         "question_sha256": [digest(row["question"]) for row in entries]}
    data["sft_feedback"] = previous_data["maze"]["feedback"]
    dump(HERE / "TRAIN_DATA.json", {k: v for k,v in data.items() if k != "test"})
    dump(HERE / "TEST_DATA.json", data["test"])
    config = read(PREVIOUS / "CONFIG.json")
    config.update(kind="ADAPTED_BASE_SFT_GRPO", K=4, methods=["grpo"], sft_epochs=4, sft_lr=0.0001,
                  teacher="GLM-5.3, two independent requests from saved public feedback",
                  upstream_sft_checkpoint_available=False, eval_seeds=[4251,4252])
    config["caps"].update(wall_seconds=2400, task_executions=32, solver_requests=60,
                          proposer_requests=10, new_tokens=30720, teacher_forwards=12,
                          backwards=12, updates=9)
    dump(HERE / "CONFIG.json", config)
    files = list(HERE.glob("*.py")) + [HERE / name for name in
            ("PLAN.md", "TRAIN_DATA.json", "TEST_DATA.json", "CONFIG.json", "CPU.log",
             "TEACHER_PROMPT.json", "collect_teacher.mjs")]
    for path in files:
        if path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")
    dump(HERE / "SEAL.json", {"files": {p.name: sha(p) for p in files},
        "previous_seal_sha256": sha(PREVIOUS/"IMPLEMENTATION_v2.json"),
        "sft_feedback_trace_sha256": sha(PREVIOUS/"real_execution/feedback_maze_scores.json"),
        "independent_test_opened_by_training": False})
    print(f"Frozen {len(data)} data roles (2 questions each), 10 new questions, unique across prior experiment.")

if __name__ == "__main__":
    main()

