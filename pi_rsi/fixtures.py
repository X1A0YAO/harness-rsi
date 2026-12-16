"""Protocol-only test doubles. No Pi, LLM, training, credentials, or task downloads."""
from __future__ import annotations
from .config import digest, dump, read, save, tasks_from


def fixture(cfg):
    rows = []
    for split, n in (("public", max(2*cfg.rounds*cfg.feedback, 1)),
                     ("score", cfg.rounds*cfg.scoring if cfg.hidden_scoring else 0), ("audit", 9)):
        for i in range(n):
            key = f"{split}-{i}"
            rows.append(dict(id=key, group=key, split=split,
                             text=f"Synthetic case {i%4} / {key}"))
    return tasks_from(rows, cfg), {"fixture.txt": "bits=0000"}


class Script:
    def __init__(self):
        self.calls = {"engineer": 0, "mentor": 0}

    def propose(self, request, key):
        bits = request["source"]["fixture.txt"].removeprefix("bits=")
        i = key % len(bits)
        edit = dict(path="fixture.txt", old=bits, new=bits[:i]+"1"+bits[i+1:])
        return dict(text=dump(dict(diagnosis=f"synthetic bit {i}", edits=[edit])), seed=key)

    def choose(self, request, key):
        return dict(index=key % len(request["cards"]), seed=key)

    def learn(self, role, weighted):
        self.calls[role] += 1
        return dict(updated=False, simulated=True, samples=len(weighted), calls=self.calls[role])

    def checkpoint(self, folder):
        save(folder/"fixture.json", self.calls)

    def restore(self, folder):
        self.calls = read(folder/"fixture.json")


class FakeJudge:
    def run(self, source, task, random_seed):
        i = int(task.id.split("-")[-1]) % 4
        ok = int(source["fixture.txt"].removeprefix("bits=")[i])
        return dict(status="scored", ok=ok, calls=0, tokens=0,
                    behavior=digest([i, ok]), trace=[f"fixture result {ok}"])
