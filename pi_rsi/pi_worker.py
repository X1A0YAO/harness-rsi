"""Optional Linux worker: pinned compiled Pi, fresh workspace, offline grader, fixed chat endpoint.

All paths in site.json are trusted administrator/user inputs. The model controls only replacement
contents of files declared in the H0 snapshot. Nothing in the task worktree executes on the host.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
import os
from pathlib import Path
import shutil
from socketserver import UnixStreamServer
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import urllib.parse

from .config import digest, dump, need, read, validate_source, seed

ISOLATION = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
             "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
             "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
             "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
             "--clearenv", "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin:/bin",
             "--setenv", "LANG", "C.UTF-8"]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def upstream(payload, timeout):
    url = os.environ["PI_RSI_CHAT_URL"]
    parts = urllib.parse.urlparse(url)
    need(parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in
         ("localhost", "127.0.0.1", "::1")), "use HTTPS or localhost only")
    http = urllib.request.build_opener(NoRedirect)
    req = urllib.request.Request(url, dump(payload).encode(), headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer "+os.environ["PI_RSI_CHAT_KEY"]})
    with http.open(req, timeout=timeout) as res:
        return res.read(32*1024*1024)


class Budget:
    """Serial broker. Usage comes from the provider, never from candidate-controlled output."""
    def __init__(self, limits, key, send=upstream):
        self.limits, self.key, self.send = limits, key, send
        self.calls = self.tokens = self.inputs = 0
        self.error = None
        self.exhausted = False
        self.transcript = []

    def request(self, obj):
        left = self.limits["tokens"]-self.tokens
        if self.error or self.exhausted or left <= 0 or self.calls >= self.limits["calls"]:
            self.exhausted = True
            return 429, b'{"error":{"message":"trajectory budget exhausted"}}'
        self.calls += 1
        try:
            need(isinstance(obj.get("messages"), list), "missing messages")
            asked = obj.get("max_tokens", obj.get("max_completion_tokens", left))
            need(type(asked) is int and asked > 0, "bad token request")
            payload = {k: obj[k] for k in ("messages", "tools", "tool_choice") if k in obj}
            payload.update(model=self.limits["snapshot"], stream=True, temperature=0.,
                           stream_options={"include_usage": True}, max_tokens=min(asked, left),
                           seed=seed(self.key, self.calls) % (2**31))
            raw = self.send(payload, self.limits["timeout"])
            chunks = [json.loads(s[5:].strip()) for s in raw.splitlines()
                      if s.startswith(b"data:") and s[5:].strip() not in (b"", b"[DONE]")]
            need(chunks and not any("error" in c for c in chunks), "bad stream")
            usage = next(c["usage"] for c in reversed(chunks) if c.get("usage"))
            used = usage["completion_tokens"]
            need(type(used) is int and 0 <= used <= payload["max_tokens"], "missing/invalid usage")
            self.tokens += used
            self.inputs += usage["prompt_tokens"]
            # Ignore server-side request ids, time and chunk boundaries.
            self.transcript.append(dict(request=digest(payload), completion_tokens=used))
            return 200, raw
        except Exception as exc:
            self.error = type(exc).__name__
            return 502, b'{"error":{"message":"solver unavailable"}}'


class Broker(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if not 0 < n <= 16_777_216:
            return self.send_error(413)
        code, data = self.server.budget.request(json.loads(self.rfile.read(n)))
        self.send_response(code)
        self.send_header("Content-Type", "text/event-stream" if code == 200 else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def isolate(work, mounts, args, timeout, stdin=""):
    cmd = ISOLATION + ["--bind", str(work), "/work", "--chdir", "/work"]
    for src, target in mounts:
        cmd.extend(["--ro-bind", str(src), target])
    return subprocess.run(cmd+["--", *args], input=stdin, capture_output=True,
                          encoding="utf8", errors="replace", timeout=timeout, check=False)


def public_events(stdout):
    result = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") != "message_end":
            continue
        msg = event.get("message", {})
        parts = msg.get("content", [])
        trace = [{k: p[k] for k in ("type", "name", "arguments", "text") if k in p}
                 for p in parts if isinstance(p, dict) and p.get("type") in ("text", "toolCall")]
        result.append(dict(role=msg.get("role"), name=msg.get("toolName"), content=trace))
    return result


def preflight(site, cfg, data, initial):
    need(shutil.which("bwrap") and Path("/usr/bin/python3").is_file(), "Linux bwrap required")
    need(cfg.solver.snapshot == site["solver"] and cfg.harness.revision == site["revision"],
         "unpinned site")
    need(read(site["initial"]) == initial, "inconsistent H0 snapshot")
    pi = Path(site["pi"]).resolve(strict=True)
    need((pi/site["entry"]).is_file() and Path(site["node"]).is_file(), "missing Pi or node")
    for name, content in initial.items():
        p = pi/name
        need(p.resolve(strict=True) == p and p.read_text(encoding="utf8") == content,
             f"mismatch for {name}")
    for q, task in data.items():
        spec = site["tasks"][q]
        need(Path(spec["workspace"]).is_dir() and Path(spec["grader"]).is_file(), f"missing {q}")
        need(spec["prompt"] == task.text, f"public description and worker prompt differ at {q}")
    need(os.environ.get("PI_RSI_CHAT_URL") and os.environ.get("PI_RSI_CHAT_KEY"),
         "set endpoint and key in the worker environment")


def execute(site, job, tmp, send=upstream):
    limits, task_id = job["solver"], job["task"]
    need(site["revision"] == job["pi_revision"] and site["solver"] == limits["snapshot"],
         "Pi revision or solver mismatch")
    files = validate_source(job["files"])
    need(digest(files) == job["source"], "job digest mismatch")
    pi = Path(site["pi"]).resolve(strict=True)
    need(Path(site["node"]).is_file(), "missing Linux node executable")
    entry = Path(site["entry"])
    need(not entry.is_absolute() and ".." not in entry.parts and (pi/entry).is_file(), "bad Pi entry")
    original = read(site["initial"])
    need(original.keys() == files.keys(), "undeclared file")
    task = site["tasks"][task_id]
    work = tmp/"work"
    shutil.copytree(task["workspace"], work, symlinks=True)
    mounts = [(pi, "/pi"), (site["node"], "/node"),
              (Path(__file__).with_name("relay.py").resolve(), "/relay.py")]
    for i, (name, code) in enumerate(files.items()):
        source = pi/name
        need(source.resolve(strict=True) == source and source.is_file() and
             source.read_text(encoding="utf8") == original[name], "unexpected Pi source")
        overlay = tmp/f"overlay{i}"
        overlay.write_text(code, encoding="utf8")
        mounts.append((overlay, "/pi/"+name))
    settings = tmp/"agent"
    settings.mkdir()
    provider = dict(baseUrl="http://127.0.0.1:18765/v1", api="openai-completions",
                    apiKey="placeholder", models=[dict(id="frozen", name="Frozen solver",
                    contextWindow=site.get("context", 32768), maxTokens=limits["tokens"])])
    (settings/"models.json").write_text(dump(dict(providers={"locked": provider})), encoding="utf8")
    # The relay copies only this provider config to its private, writable tmpfs home.
    broker_path = tmp/"broker.sock"
    budget = Budget(limits, job["seed"], send)
    deadline = time.monotonic()+limits["timeout"]-2
    def remaining():
        return max(.01, deadline-time.monotonic())
    with UnixStreamServer(str(broker_path), Broker) as server:
        server.budget = budget
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        try:
            args = ["/usr/bin/python3", "-I", "/relay.py", "/pi/"+str(entry)]
            agent = isolate(work, mounts+[(broker_path, "/broker.sock"),
                                          (settings/"models.json", "/locked-provider.json")],
                            args, remaining(), task["prompt"])
        finally:
            server.shutdown()
            thread.join()
    need(not budget.error, f"solver failure: {budget.error}")
    trace = public_events(agent.stdout)
    valid = (agent.returncode == 0 or budget.exhausted) and budget.calls > 0
    result = dict(task=task_id, seed=job["seed"], pi_revision=site["revision"],
                  source=job["source"], solver=site["solver"], calls=budget.calls,
                  tokens=budget.tokens, input_tokens=budget.inputs, exhausted=budget.exhausted,
                  transcript=budget.transcript, status="invalid_program")
    if valid:
        # Run an independent fixed verifier after Pi and its descendants have exited.
        grade = isolate(work, [(task["grader"], "/grade.py")],
                        ["/usr/bin/python3", "-I", "/grade.py"], remaining())
        need(grade.returncode in (0, 1), "grader infrastructure failure")
        result.update(status="scored", ok=int(grade.returncode == 0), trace=trace,
                      behavior=digest([budget.transcript, trace]))
    else:
        result["error"] = agent.stderr[-1000:]
    return result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="pirsi-", dir="/tmp") as d:
        print(dump(execute(read(sys.argv[1]), json.load(sys.stdin), Path(d))))
