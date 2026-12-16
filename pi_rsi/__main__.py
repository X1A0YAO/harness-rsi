"""Use python -m pi_rsi --help from the repository root."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import shutil
import sys

from .backend import Judge
from .config import load, dump, need, read, tasks_from, validate_source
from .runner import evolve, audit


def inputs(cfg):
    h, s = cfg.harness, cfg.solver
    need(h.revision and h.source and cfg.tasks and s.snapshot, "pin Pi, solver, data and source")
    need(s.command and shutil.which(s.command[0]), "supply the trusted isolated worker argv")
    need(Path(cfg.tasks).is_file() and Path(h.source).is_file(), "task split or Pi snapshot absent")
    data = tasks_from(read(cfg.tasks), cfg)
    initial = validate_source(read(h.source))
    if s.command[1:3] == ["-m", "pi_rsi.pi_worker"]:
        from .pi_worker import preflight
        need(len(s.command) == 4, "supply site.json for pi_worker")
        preflight(read(s.command[3]), cfg, data, initial)
    return data, initial


def main():
    p = argparse.ArgumentParser(description="Controlled Pi Harness evolution")
    p.add_argument("action", choices=["plan", "check", "simulate", "run", "audit"])
    p.add_argument("config", help="JSON or YAML")
    p.add_argument("--out", type=Path, help="new run directory, or existing parent for audit/resume")
    p.add_argument("--evaluation", type=Path, help="new, separate audit output")
    p.add_argument("--resume", action="store_true", help="only at sealed round boundaries")
    p.add_argument("--stop-after", type=int)
    a = p.parse_args()
    cfg = load(a.config)
    if a.action == "plan":
        return dict(config=asdict(cfg), maximum_train=cfg.upper_bound(), executed=False)
    if a.action == "simulate":
        from .fixtures import fixture, Script, FakeJudge
        data, initial = fixture(cfg)
        judge, policy, mode = FakeJudge(), Script(), "SYNTHETIC_ONLY"
    else:
        data, initial = inputs(cfg)
        if cfg.harness.mode != "static" and a.action != "audit":
            root = Path(cfg.engineer.model)
            for name in ["config.json", "tokenizer.json", "model.safetensors.index.json"]:
                need((root/name).is_file(), f"missing local model file {name}")
            index = read(root/"model.safetensors.index.json")["weight_map"]
            need(index and all((root/f).is_file() for f in set(index.values())), "missing model shards")
        if a.action == "check":
            return dict(status="inputs_only", executed=False,
                        limits=cfg.upper_bound(sum(t.split == "audit" for t in data.values())))
        mode, judge, policy = "LIVE", Judge(cfg), None
    need(a.out is not None, "--out required")
    if a.action == "audit":
        need(a.evaluation and not a.resume and a.stop_after is None, "use --evaluation for audit")
        report = audit(cfg, data, initial, judge, a.out, a.evaluation, mode)
        return {k: v for k, v in report.items() if k != "rounds"}
    need(a.evaluation is None, "use the separate audit command")
    need(a.stop_after is None or 1 <= a.stop_after <= cfg.rounds, "bad stop round")
    need(a.out.is_dir() if a.resume else not a.out.exists(), "output already exists or missing on resume")
    if a.action == "run" and cfg.harness.mode != "static":
        from .local import QwenPolicy
        policy = QwenPolicy(cfg)
    summary = evolve(cfg, data, initial, policy, judge, a.out, mode, a.resume, a.stop_after)
    if a.action == "simulate" and summary["status"] == "complete" and not (a.out/"fixture_audit").exists():
        report = audit(cfg, data, initial, judge, a.out, a.out/"fixture_audit", mode)
        summary["synthetic_checks"] = len(report["rounds"])
    return summary


if __name__ == "__main__":
    try:
        print(dump(main()))
    except (ValueError, FileNotFoundError, TypeError) as exc:
        sys.exit(f"Pi-RSI: {exc}")
