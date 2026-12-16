"""Experiment schema, immutable source snapshots and split validation."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random


def dump(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(x):
    return hashlib.sha256(dump(x).encode()).hexdigest()


def seed(*parts):
    return int(digest(parts)[:15], 16)


def rng(*parts):
    return random.Random(seed(*parts))


def need(cond, message):
    if not cond:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(dump(obj) + "\n")


@dataclass(frozen=True)
class Engineer:
    trainable: bool = False
    model: str = ""
    candidates: int = 4
    rho: float = .5
    penalty: float = .5
    invalid_penalty: float = 1.
    rank: int = 8
    lr: float = 1e-4
    temperature: float = .8
    input_tokens: int = 16384
    output_tokens: int = 4096


@dataclass(frozen=True)
class Mentor:
    level: str = "L1"
    alpha: float = .5
    window: int = 5
    lr: float = 1e-4
    mlp_lr: float = .01
    epsilon: float = .1
    history: int = 5
    neighbors: int = 8


@dataclass(frozen=True)
class Harness:
    mode: str = "recursive"
    revision: str = ""
    source: str = ""


@dataclass(frozen=True)
class TaskPool:
    mode: str = "P2"
    capacity: int = 32
    check_size: int = 4


@dataclass(frozen=True)
class Solver:
    snapshot: str = ""
    calls: int = 8
    tokens: int = 8192
    timeout: int = 300
    command: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Config:
    seed: int = 42
    rounds: int = 5
    feedback: int = 5
    hidden_scoring: bool = False
    scoring: int = 5
    tasks: str = ""
    engineer: Engineer = field(default_factory=Engineer)
    mentor: Mentor = field(default_factory=Mentor)
    harness: Harness = field(default_factory=Harness)
    task_pool: TaskPool = field(default_factory=TaskPool)
    solver: Solver = field(default_factory=Solver)

    def __post_init__(self):
        e, m, h, p, s = self.engineer, self.mentor, self.harness, self.task_pool, self.solver
        for obj in (self, e, m, h, p, s):
            for f in fields(obj):
                v = getattr(obj, f.name)
                if f.type == "int":
                    need(type(v) is int and v >= (0 if f.name == "seed" else 1), f.name)
                if f.type == "float":
                    need(type(v) in (int, float) and math.isfinite(v) and v >= 0, f.name)
                if f.type == "str":
                    need(isinstance(v, str), f.name)
        need(type(e.trainable) is bool, "engineer.trainable must be a Boolean")
        need(type(self.hidden_scoring) is bool, "hidden_scoring must be a Boolean")
        need(h.mode in ("static", "reset", "recursive"), "unknown harness.mode")
        need(p.mode in ("P0", "P1", "P2"), "unknown task_pool.mode")
        need(m.level in ("L0", "L1", "L1-D", "L2", "L3", "L4"), "unknown mentor.level")
        need(m.level in ("L0", "L1") or p.mode == "P2", "L1-D/L2/L3/L4 require P2")
        need(h.mode != "static" or (not e.trainable and p.mode == "P0"
                                     and m.level in ("L0", "L1")), "static requires frozen + P0 + L0/L1")
        need(e.candidates >= 2 and 0 < e.temperature and min(e.lr, m.lr, m.mlp_lr) > 0,
             "invalid sampling or learning rate")
        need(max(e.rho, e.penalty, e.invalid_penalty, m.alpha, m.epsilon) <= 1, "invalid coefficient")
        need(p.check_size <= p.capacity, "check_size exceeds capacity")
        need(m.level not in ("L3", "L4") or p.capacity <= 32, "at most 32 LLM choices")
        need(isinstance(s.command, list) and all(isinstance(x, str) and x for x in s.command),
             "solver.command must be argv")

    def upper_bound(self, audit_tasks=0):
        active = self.harness.mode != "static"
        checks = self.task_pool.check_size if self.task_pool.mode != "P0" else 0
        candidates = 2*self.engineer.candidates
        per_round = 2*self.feedback  # Parent traces double as the feedback baseline.
        if not self.hidden_scoring or self.task_pool.mode == "P2":
            per_round += candidates*self.feedback
        if self.hidden_scoring:
            per_round += (1+candidates)*self.scoring
        # No pre-existing pool on round one.
        train = self.rounds*per_round + (self.rounds-1)*3*checks if active else 0
        return dict(engineer_samples=2*self.engineer.candidates*self.rounds if active else 0,
                    mentor_actions=self.rounds if self.mentor.level in ("L3", "L4") else 0,
                    task_runs=train, audit_runs=audit_tasks*(self.rounds+1 if active else 1),
                    solver_calls_per_task=self.solver.calls, solver_tokens_per_task=self.solver.tokens)


def load(path):
    path = Path(path)
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    else:
        data = read(path)
    for name, typ in (("engineer", Engineer), ("mentor", Mentor), ("task_pool", TaskPool),
                      ("harness", Harness), ("solver", Solver)):
        if name in data:
            data[name] = typ(**data[name])
    return Config(**data)


def validate_source(files):
    need(isinstance(files, dict) and files, "empty Pi snapshot")
    for path, content in files.items():
        name = PurePosixPath(path)
        need(bool(name.parts) and str(name) == path and not name.is_absolute()
             and ".." not in name.parts and not any(c in path for c in "\\:\0\n")
             and isinstance(content, str) and "\0" not in content, f"bad source file {path}")
    return files


@dataclass(frozen=True)
class Task:
    id: str
    group: str
    text: str
    split: str
    reusable: bool = False


def tasks_from(rows, cfg, *, full_development=False):
    """A group identifies a duplicate cluster, determined before running."""
    data, groups, texts = {}, set(), set()
    for raw in rows:
        # Public feedback is reusable unless the data owner explicitly opts out.
        t = Task(**{"reusable": raw.get("split") == "public", **raw})
        need(all(isinstance(s, str) and s.strip() for s in [t.id, t.group, t.text]), "empty task field")
        key = " ".join(t.text.casefold().split())
        need(t.id not in data and t.group not in groups and key not in texts,
             f"duplicate/overlap at task {t.id}. Use one representative per group.")
        need(t.split in ("public", "score", "audit"), "bad split")
        need(type(t.reusable) is bool and (not t.reusable or t.split != "audit"), "bad reuse flag")
        data[t.id] = t
        groups.add(t.group)
        texts.add(key)
    sizes = {k: sum(t.split == k for t in data.values()) for k in ("public", "score", "audit")}
    if full_development:
        need(sizes == {"public":66, "score":0, "audit":0} and not cfg.hidden_scoring
             and not cfg.engineer.trainable and cfg.mentor.level=="L1" and cfg.rounds==10
             and cfg.harness.mode=="recursive" and cfg.task_pool.mode=="P2",
             "development-only split not authorized for this configuration")
        need(all(x.reusable for x in data.values()), "full development requires reuse")
        return data
    need(sizes["audit"] > 0, "missing isolated audit tasks")
    if cfg.harness.mode != "static":
        need(sizes["public"] >= 2*cfg.rounds*cfg.feedback, "insufficient distinct public tasks")
        if cfg.hidden_scoring:
            need(sizes["score"] >= cfg.rounds*cfg.scoring, "insufficient hidden scoring tasks")
        if cfg.task_pool.mode != "P0":
            need(any(t.split == "public" and t.reusable for t in data.values()),
                 "pool has no reusable public tasks")
    return data
