"""No credentials, no network upstream and no language model. Linux test uses real bwrap."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from .config import digest, dump
from .pi_worker import Budget, execute
from .backend import Judge, Episodes
from .config import Config, Solver, Task


def fake_stream(payload, timeout):
    assert payload["model"] == "dummy" and payload["temperature"] == 0
    return b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":1}}\n\ndata: [DONE]\n\n'


class WorkerTest(unittest.TestCase):
    def test_proxy_owns_budget(self):
        b = Budget(dict(tokens=2, calls=20, snapshot="dummy", timeout=9), 42, fake_stream)
        for _ in range(2):
            self.assertEqual(b.request({"model": "override", "messages": [], "temperature": 12})[0], 200)
        self.assertEqual(b.request({"messages": []})[0], 429)
        self.assertEqual((b.tokens, b.calls, b.inputs), (2, 2, 20))
        broken = Budget(b.limits, 42, lambda *x: b'data: {"choices": []}\n')
        self.assertEqual(broken.request({"messages": []})[0], 502)
        self.assertTrue(broken.error)

    def test_external_contract(self):
        stub = ("import sys,json; x=json.load(sys.stdin); "
                "x.update(solver=x['solver']['snapshot'],ok=1,status='scored',calls=1,"
                "tokens=2,trace=['trace'],behavior='version');print(json.dumps(x))")
        cmd = [sys.executable, "-I", "-c", stub]
        cfg = Config(solver=Solver(snapshot="frozen", command=cmd))
        with tempfile.TemporaryDirectory() as d:
            task = Task("trial", "g", "text", "public")
            runner = Episodes(cfg, Judge(cfg), Path(d))
            row = runner.run({"a": "source"}, task, 42, "feedback", "parent")
            self.assertEqual(row["trace"], ["trace"])
            cmd[-1] = stub.replace("calls=1", "calls=1000")
            with self.assertRaises(ValueError):
                runner.run({"a": "source"}, task, 42, "score", "parent")

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("bwrap"), "requires Linux/bwrap")
    def test_sandbox_overlay_proxy_and_grader(self):
        # The stand-in is a local Python script in place of node+Pi.
        script = """
import json,sys,urllib.request,pathlib,os
assert 'PI_RSI_CHAT_KEY' not in os.environ
assert not pathlib.Path('/grade.py').exists()
assert pathlib.Path('/tmp/.pi/agent/models.json').exists()
assert pathlib.Path('/pi/flow.js').read_text()=='patched'
assert sys.argv[-1]=='repair task'
assert pathlib.Path('result').read_text()=='old'
data=urllib.request.urlopen('http://127.0.0.1:18765/v1/chat/completions',data=b'{"messages":[]}').read()
assert b'completion_tokens' in data
pathlib.Path('result').write_text('new')
print(json.dumps(dict(type='message_end',message=dict(role='assistant',content=[dict(type='text',text='done')]))))
"""
        with tempfile.TemporaryDirectory(dir="/tmp") as d:
            home = Path(d)
            for p in ("pi", "project", "tmp"):
                (home/p).mkdir()
            (home/"project/result").write_text("old")
            (home/"pi/cli.py").write_text(script)
            (home/"pi/flow.js").write_text("original")
            (home/"H0.json").write_text(dump({"flow.js": "original"}))
            (home/"verify.py").write_text("from pathlib import Path\n"
                "assert not Path('/pi').exists()\nassert Path('result').read_text() == 'new'\n"
                "assert not Path('/broker.sock').exists()")
            spec = dict(workspace=str(home/"project"), prompt="repair task", grader=str(home/"verify.py"))
            site = dict(revision="abc", solver="dummy", pi=str(home/"pi"), entry="cli.py",
                        initial=str(home/"H0.json"), node="/usr/bin/python3", tasks={"test": spec})
            program = {"flow.js": "patched"}
            job = dict(task="test", solver=dict(snapshot="dummy", calls=2, tokens=5, timeout=15),
                       source=digest(program), files=program, seed=4, pi_revision="abc")
            r = execute(site, job, home/"tmp", fake_stream)
            self.assertEqual(r["status"], "scored", r)
            self.assertEqual((r["ok"], r["calls"], r["tokens"]), (1, 1, 1))
            self.assertEqual(r["trace"][0]["content"][0]["text"], "done")
            self.assertEqual((home/"project/result").read_text(), "old")
            self.assertEqual((home/"pi/flow.js").read_text(), "original")
