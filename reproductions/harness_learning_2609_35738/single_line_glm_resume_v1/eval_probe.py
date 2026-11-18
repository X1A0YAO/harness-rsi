"""Evaluate completed GLM proposals against the unchanged one-line contract."""
import ast
import difflib
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "single_line_probe_v1"
sys.path[:0] = [str(PRIOR), str(HERE.parent / "adapted_grpo_rloo_v1")]
from common import dump, read, sha
from probe import ADAPTED, LIMIT, PARENT, SOLVER_SEED, TARGET, compare, edit_line, load_inputs, requests

def prepare():
    from experiment import realise
    from tokenizers import Tokenizer
    parent, prompt, question, cfg = load_inputs()
    expected = read(PRIOR/"execution/INPUT_SHA256.json")
    if sha(PARENT) != expected[PARENT.name] or sha(PRIOR/"probe.py") != expected["probe.py"]:
        raise RuntimeError("Frozen Seed or one-line test changed")
    if prompt != read(PRIOR/"execution/PROMPT.json") or question != read(PRIOR/"execution/QUESTION.json")["question"]:
        raise RuntimeError("Frozen prompt or task changed")
    spec = read(ADAPTED/"MODEL_SPEC.json")
    path = Path(spec["native_path"])/"tokenizer.json"
    want = next(f["sha256"] for f in spec["native_files"] if f["name"] == path.name)
    if sha(path) != want:
        raise RuntimeError("Tokenizer identity changed")
    tokenizer = Tokenizer.from_file(str(path))
    sources = sorted(HERE.glob("*/RESPONSES.json"))
    slots = {}
    for receipt in sources:
        archived = read(receipt)
        if archived["model"] != "glm-5.3" or not archived["cleanup_confirmed"]:
            raise RuntimeError("GLM transport evidence is incomplete")
        for response in archived["rows"]:
            slots[response["index"]] = dict(response, source=str(receipt.relative_to(HERE)))
    rows = []
    for index in range(4):
        key = f"glm_{index+1}"
        response = slots.get(index)
        row = {"key":key,"index":index,"provider_status":response["status"] if response else "unattempted",
               "infrastructure_error":response.get("error") if response else None,
               "transport_receipt":response["source"] if response else None,"passed":None}
        if response and response["status"]=="completed":
            text = response["reply"]
            (HERE/f"{key}_reply.txt").write_text(text,encoding="utf-8")
            count = len(tokenizer.encode(text,add_special_tokens=False).ids)+1
            patch, status, detail = realise(text,parent)
            code = patch.candidate_code
            if code is not None:
                (HERE/f"{key}.py").write_text(code,encoding="utf-8")
                diff = difflib.unified_diff(parent.splitlines(keepends=True),code.splitlines(keepends=True),
                                           fromfile="seed.py",tofile=f"{key}.py")
                (HERE/f"{key}.diff").write_text("".join(diff),encoding="utf-8")
            replacement = edit_line(parent,code) if code is not None else None
            row.update(reply_tokens_with_eos=count,within_limit=count<=LIMIT,parse_status=patch.status,
                static_status=status,errors=patch.errors,static_detail=detail,manifest=patch.manifest,
                only_target_line_changed=replacement is not None,replacement=replacement,
                source_sha256=sha(HERE/f"{key}.py") if code is not None else None,
                run_eligible=status=="ok" and count<=LIMIT,
                passed=False if status!="ok" or count>LIMIT else None,execution_status=None)
        rows.append(row)
    dump(HERE/"PREPARED.json",{"rows":rows,"prompt_sha256":sha(PRIOR/"execution/PROMPT.json"),
        "task_file_sha256":sha(PRIOR/"execution/QUESTION.json"),"tokenizer_sha256":want,
        "eligible":sum(x.get("run_eligible",False) for x in rows)})
    print("CPU screening",[(r["key"],r["provider_status"],r.get("static_status"),r.get("reply_tokens_with_eos")) for r in rows])

def execute():
    from executor import execute as trial
    from runtime import Engine
    prepared = read(HERE/"PREPARED.json")
    parent, prompt, question, cfg = load_inputs()
    if prepared["prompt_sha256"]!=sha(PRIOR/"execution/PROMPT.json") or prepared["task_file_sha256"]!=sha(PRIOR/"execution/QUESTION.json"):
        raise RuntimeError("Frozen prompt or task mismatch after screening")
    if prepared["eligible"]==0:
        raise RuntimeError("No locally executable GLM replies")
    out = HERE/"execution"
    out.mkdir()
    try:
        cfg["caps"].update(wall_seconds=900,proposer_requests=0,solver_requests=9,task_executions=5,
                           new_tokens=3456,teacher_forwards=0,backwards=0,updates=0)
        os.environ.update(cfg["prompt_environment"])
        engine = Engine(out,cfg)
        frozen = read(PRIOR/"execution/RESULTS.json")
        if engine.adapter_sha() != frozen["adapter_sha256"] or engine.base_sha!=frozen["final"]["base_sha256_before"]:
            raise RuntimeError("Frozen Solver or Base adapter mismatch")

        def run(code,key):
            verdict = trial(code,question,engine,SOLVER_SEED,out,key)
            if verdict.get("child_returncode")!=0 or verdict.get("error")=="child timeout/EOF":
                raise RuntimeError(f"Executor infrastructure failure on {key}")
            return verdict,requests(read(out/f"{key}.json"))

        seed, baseline = run(parent,"seed")
        old = requests(read(PRIOR/"execution/seed.json"))
        if seed["status"]!="ok" or len(baseline)!=1 or baseline!=old:
            raise RuntimeError("Seed message and settings changed")
        assert baseline[0]["messages"][0]["content"].endswith(ast.literal_eval(TARGET.strip()))
        for row in prepared["rows"]:
            if not row.get("run_eligible"):
                continue
            key=row["key"]
            path=HERE/f"{key}.py"
            if sha(path)!=row["source_sha256"]:
                raise RuntimeError("Candidate changed after screening")
            reply=(HERE/f"{key}_reply.txt").read_text()
            if len(engine.tok.encode(reply,add_special_tokens=False))+1!=row["reply_tokens_with_eos"]:
                raise RuntimeError("Native tokenizer count does not match CPU screening")
            verdict, observed=run(path.read_text(),key)
            comparisons=[compare(baseline[0],req,row["replacement"]) for req in observed]
            row.update(execution_status=verdict["status"],solver_calls=len(observed),
                comparisons=comparisons,passed=bool(verdict["status"]=="ok" and len(comparisons)==1 and
                    comparisons[0]["only_target_message_changed"]))
            dump(out/f"{key}_result.json",row)
        final=engine.final()
        if final["counts"]["updates"] or engine.adapter_sha()!=frozen["adapter_sha256"]:
            raise RuntimeError("Parameters changed during evaluation")
        dump(out/"RESULTS.json",{"rows":prepared["rows"],"final":final,"seed_request_exactly_reproduced":True})
    except BaseException as exc:
        dump(out/"FAILURE.json",{"error":repr(exc),"traceback":traceback.format_exc()})
        raise

if __name__=="__main__":
    if sys.argv[1:]==["--prepare"]:
        prepare()
    elif len(sys.argv)==1:
        execute()
    else:
        raise ValueError("Unknown argument")

