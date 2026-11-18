"""Build the teacher input exclusively from the saved public maze feedback."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "adapted_grpo_rloo_v1"
sys.path.insert(0, str(PREVIOUS))
from common import UP, dump, read

def build():
    import os
    from experiment import messages
    os.environ.update(read(PREVIOUS / "CONFIG.json")["prompt_environment"])
    parent = (UP / "harness_evolve/seeds/reasoning_gym_baseline.py").read_text()
    evidence = read(PREVIOUS / "real_execution/feedback_maze_scores.json")
    feedback = read(PREVIOUS / "DATA.json")["maze"]["feedback"]["entries"]
    return messages("maze", parent, evidence, feedback)

if __name__ == "__main__":
    dump(HERE / "TEACHER_PROMPT.json", build())

