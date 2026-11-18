"""Paired zero-update check for a single, live string-literal edit."""
import ast
import difflib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADAPTED = HERE.parent / "adapted_grpo_rloo_v1"
LAST = HERE.parent / "base_four_samples_v1"
sys.path.insert(0, str(ADAPTED))
from common import ROOT, UP, dump, read, sha

TARGET = '    "Output only the answer in the requested format, no extra commentary."'
SEEDS = (4251, 4252, 4253, 4254)
SOLVER_SEED = 420001
LIMIT = 768
WALL_SECONDS = 1800
PARENT = UP / "harness_evolve/seeds/reasoning_gym_baseline.py"

def edit_line(parent, candidate):
    old, new = parent.splitlines(keepends=True), candidate.splitlines(keepends=True)
    index = [i for i, line in enumerate(old) if line.rstrip("\r\n") == TARGET]
    if len(index) != 1:
        raise RuntimeError("Seed target is ambiguous")
    i = index[0]
    if len(old) != len(new) or old[:i] != new[:i] or old[i+1:] != new[i+1:] or old[i] == new[i]:
        return None
    try:
        value = ast.literal_eval(new[i].strip())
    except (ValueError, SyntaxError):
        return None
    return value if isinstance(value, str) and value.strip() and value != ast.literal_eval(TARGET.strip()) else None

def requests(result):
    return [e for e in result["events"] if e["kind"] == "solver"]

def compare(seed, candidate, replacement):
    old, new = seed["messages"], candidate["messages"]
    fields = []
    for i in range(max(len(old), len(new))):
        before = old[i] if i < len(old) else {}
        after = new[i] if i < len(new) else {}
        for key in sorted(before.keys() | after.keys()):
            fields.append({"index": i, "field": key, "changed": before.get(key) != after.get(key),
                           "before": before.get(key), "after": after.get(key)})
    expected = [{"index":0,"field":"content"}]
    changes = [{"index": r["index"], "field": r["field"]} for r in fields if r["changed"]]
    old_suffix = ast.literal_eval(TARGET.strip())
    old_system = old[0]["content"]
    matches = (replacement is not None and old_system.endswith(old_suffix) and changes == expected
               and new[0]["content"] == old_system[:-len(old_suffix)] + replacement
               and seed["kwargs"] == candidate["kwargs"])
    return {"fields":fields, "kwargs_before":seed["kwargs"],"kwargs_after":candidate["kwargs"],
            "only_target_message_changed":matches, "changed_fields":changes}

def load_inputs():
    prior = read(LAST/"execution/INPUTS.json")
    for path, expected in prior["files"].items():
        if sha(ROOT/path)!=expected:
            raise RuntimeError(f"Prior input changed: {path}")
    seal = read(ADAPTED/"IMPLEMENTATION_v2.json")
    for anchor, key in ((ADAPTED,"source_sha256"),(ROOT,"external_source_sha256")):
        for path, expected in seal[key].items():
            if sha(anchor/path)!=expected:
                raise RuntimeError(f"Validated engine or parser changed: {path}")
    parent = PARENT.read_text()
    if parent != (LAST/"execution/seed.py").read_text():
        raise RuntimeError("Seed changed")
    prompt = read(LAST/"execution/PROMPT.json")
    question = read(LAST/"execution/SCORING_DATA.json")["entries"][0]["question"]
    addition = (
        "\n\n# Diagnostic edit scope\n"
        "Rewrite exactly this single Python string literal line of SYSTEM_PROMPT:\n"
        f"{TARGET}\n"
        "Rephrase it in your own words so the Solver is asked to return only its final answer "
        "inside the <answer> tags. Use exactly one SEARCH/REPLACE block whose SEARCH is the "
        "exact line above including indentation and whose REPLACE is one string-literal line. "
        "Leave all other lines and code unchanged. Emit the block and the required CHANGE_MANIFEST."
    )
    prompt[-1]["content"] += addition
    if any(question in m["content"] for m in prompt):
        raise RuntimeError("Scoring question exposed in prompt")
    config = read(ADAPTED/"CONFIG.json")
    config.update(kind="SINGLE_LINE_ZERO_UPDATE", methods=[], groups_per_method=0, K=4,
                  proposer_seeds=list(SEEDS), solver_seed=SOLVER_SEED)
    config["caps"].update(wall_seconds=WALL_SECONDS, proposer_requests=4, solver_requests=17,
                          task_executions=9, new_tokens=9600, teacher_forwards=0, backwards=0, updates=0)
    for old in ("data_sha256","plan_sha256"):
        config.pop(old, None)
    return parent, prompt, question, config

def cpu_check(parent):
    from experiment import realise
    replacement = '    "<answer> tags only, please."'
    sample = (f"<<<<<<< SEARCH\n{TARGET}\n=======\n{replacement}\n>>>>>>> REPLACE\n"
              '===CHANGE_MANIFEST===\n{"changes":[{"id":"one","description":"Restate the response format"}]}')
    patch, status, detail = realise(sample, parent)
    assert status=="ok", detail
    assert edit_line(parent, patch.candidate_code)=="<answer> tags only, please."
    assert edit_line(parent, patch.candidate_code+"\n# extra\n") is None
    assert edit_line(parent, parent) is None
    def event(text, question="fixture"):
        return {"messages":[{"role":"system","content":"Prefix. "+text},
                            {"role":"user","content":question}],"kwargs":{"temperature":0.7}}
    baseline = event(ast.literal_eval(TARGET.strip()))
    edited = event("<answer> tags only, please.")
    assert compare(baseline, edited, "<answer> tags only, please.")["only_target_message_changed"]
    assert not compare(baseline, event("<answer> tags only, please.","changed question"),
                       "<answer> tags only, please.")["only_target_message_changed"]
    assert not compare(baseline, baseline, "<answer> tags only, please.")["only_target_message_changed"]
    print("PASS: locked source, target literal, official patch application, exact-one-line and request checks.")

def run(out, parent, prompt, question, config):
    from executor import execute
    from experiment import realise
    from runtime import Engine
    os.environ.update(config["prompt_environment"])
    engine = Engine(out, config)
    initial = engine.adapter_sha()
    former = read(LAST/"execution/RESULTS.json")["base_adapter_sha256"]
    if initial != former:
        raise RuntimeError("Base Proposer identity changed")
    def execute_trial(code, key):
        verdict = execute(code, question, engine, SOLVER_SEED, out, key)
        if verdict.get("child_returncode") != 0 or verdict.get("error") == "child timeout/EOF":
            raise RuntimeError(f"Infrastructure failure in {key}, see executor logs")
        return verdict, requests(read(out/f"{key}.json"))
    seed, baseline = execute_trial(parent, "seed")
    if seed["status"] != "ok" or len(baseline) != 1:
        raise RuntimeError("Seed request canary failed")
    assert baseline[0]["messages"][0]["content"].endswith(ast.literal_eval(TARGET.strip()))

    def assess(key, text, *, provider, sampled=None):
        count = len(engine.tok.encode(text, add_special_tokens=False))+1
        within = count <= LIMIT and (sampled is None or not sampled["truncated"])
        patch, status, detail = realise(text, parent)
        candidate = patch.candidate_code
        verdict, observed, comparison = None, [], None
        replacement = None
        if candidate is not None:
            (out/f"{key}.py").write_text(candidate, encoding="utf-8")
            difference = difflib.unified_diff(parent.splitlines(keepends=True), candidate.splitlines(keepends=True),
                                              fromfile="seed.py", tofile=f"{key}.py")
            (out/f"{key}.diff").write_text("".join(difference), encoding="utf-8")
            replacement = edit_line(parent, candidate)
        if status == "ok":
            verdict, observed = execute_trial(candidate, key)
            if len(observed)==1:
                comparison = compare(baseline[0], observed[0], replacement)
            elif observed:
                comparison = {"multiple_calls":[compare(baseline[0], call, replacement) for call in observed]}
            if comparison:
                dump(out/f"{key}_message_diff.json",comparison)
        passed = bool(within and replacement is not None and comparison and
                      comparison.get("only_target_message_changed") and verdict["status"] == "ok")
        row = {"key":key, "provider":provider, "status":status, "parse_status":patch.status,
               "errors":patch.errors, "static_detail":detail, "manifest":patch.manifest,
               "qwen_reply_tokens_with_eos":count,"within_limit":within,
               "truncated":sampled["truncated"] if sampled else None,
               "only_target_line_changed":replacement is not None, "replacement":replacement,
               "execution_status":verdict["status"] if verdict else None, "solver_calls":len(observed),
               "passed":passed,"message_comparison":comparison}
        dump(out/f"{key}_result.json",row)
        return row

    local=[]
    for index, seed_value in enumerate(SEEDS,1):
        key = f"local_{index}"
        generation = engine.generate(prompt, "proposer", seed_value, key)
        local.append(assess(key, generation["text"], provider="qwen3-1.7b", sampled=generation))
    dump(out/"LOCAL_COMPLETE.json",local)
    remote = []
    if not any(row["passed"] for row in local):
        node = "/mnt/c/Program Files/nodejs/node.exe"
        script = subprocess.check_output(["wslpath","-w",str(HERE/"collect_glm.mjs")], text=True, timeout=5).strip()
        with (out/"GLM.log").open("x") as log:
            p=subprocess.run([node,script], stdout=log, stderr=subprocess.STDOUT,
                             timeout=max(1,min(820,engine.deadline-__import__("time").monotonic())))
        archive=read(out/"glm/RESPONSES.json") if (out/"glm/RESPONSES.json").exists() else {}
        for row in archive.get("rows",[]):
            if row["status"]=="completed":
                remote.append(assess(f"glm_{row['index']+1}",row["reply"],provider="glm-5.3"))
            else:
                remote.append({"key":f"glm_{row['index']+1}","provider":"glm-5.3",
                               "infrastructure_status":row["status"],"passed":None})
        dump(out/"GLM_COMPLETE.json",remote)
        if p.returncode or not archive.get("cleanup_confirmed"):
            raise RuntimeError("GLM infrastructure failure, see GLM.log")
    final = engine.final()
    if initial != engine.adapter_sha() or final["counts"]["updates"]:
        raise RuntimeError("Zero update contract failed")
    dump(out/"RESULTS.json", {"local":local,"glm":remote,"glm_triggered":not any(x["passed"] for x in local),
                              "final":final,"adapter_sha256":initial})

def main():
    parent, prompt, question, config = load_inputs()
    if sys.argv[1:] == ["--cpu-check"]:
        cpu_check(parent)
        return
    if len(sys.argv)!=1:
        raise ValueError("Unknown arguments")
    out=HERE/"execution"
    out.mkdir()
    try:
        dump(out/"CONFIG.json",config)
        dump(out/"PROMPT.json",prompt)
        dump(out/"QUESTION.json",{"question":question})
        dump(out/"INPUT_SHA256.json",{p.name:sha(p) for p in (PARENT,HERE/"probe.py",HERE/"collect_glm.mjs",HERE/"PLAN.md")})
        (out/"seed.py").write_text(parent,encoding="utf-8")
        run(out,parent,prompt,question,config)
    except BaseException as exc:
        dump(out/"FAILURE.json",{"error":repr(exc),"traceback":traceback.format_exc()})
        raise

if __name__=="__main__":
    main()

