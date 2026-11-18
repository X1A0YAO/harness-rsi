"""Download and verify the prequantized NF4 package derived from Qwen/Qwen3-4B."""
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
MODEL_ID="unsloth/Qwen3-4B-bnb-4bit"
REVISION="cad0bedfdd862093a12af478cb974ab2addd0e0a"
DEST=Path("/home/lxy/harness-rsi-models/Qwen3-4B-bnb-4bit")/REVISION
EXPECTED="c967a5a3e4a45fbcbf8f56bfe725accce40676ee869f7ee49cde66ebf286202c"
MODEL_BYTES=2653133895
sys.path.insert(0,str(HERE.parent/"qwen3_4b_nf4_v1"))
import download_model as official

def digest_file(path):
    return official.sha256(path)

def collect_range(start,end,parts):
    finished=parts/f"{start:012d}.part"
    kept=parts/f"{start:012d}.partial"
    part_size=end-start+1
    if finished.exists() and finished.stat().st_size==part_size:return finished
    temp=parts/f"{start:012d}.incoming"
    for attempt in range(1,7):
        have=kept.stat().st_size if kept.exists() else 0
        if have==part_size:
            kept.rename(finished)
            return finished
        low=start+have
        left=part_size-have
        t=time.monotonic()
        endpoint="https://huggingface.co" if attempt % 2 else "https://hf-mirror.com"
        route=f"{endpoint}/{MODEL_ID}/resolve/{REVISION}/model.safetensors"
        url=f"{route}?download=true&deployment_range={low}&deployment_attempt={os.getpid()}-{attempt}"
        temp.unlink(missing_ok=True)
        p=subprocess.run(["curl","-fsSL","--connect-timeout","18","--speed-limit","16384","--speed-time","50",
            "--max-time","360","--max-filesize",str(left),"-r",f"{low}-{end}","-o",str(temp),
            "-w","%{http_code} %header{content-range}",url],capture_output=True,text=True)
        verdict=p.stdout.strip()
        actual=temp.stat().st_size if temp.exists() else 0
        if verdict==f"206 bytes {low}-{end}/{MODEL_BYTES}" and 0<actual<=left:
            with kept.open("ab") as write,temp.open("rb") as read:
                shutil.copyfileobj(read,write)
        if temp.exists():temp.unlink()
        cumulative=kept.stat().st_size if kept.exists() else 0
        print(f"range={start}-{end} attempt={attempt} exit={p.returncode} received={actual} kept={cumulative}/{part_size} elapsed={time.monotonic()-t:.1f}s",flush=True)
        if cumulative==part_size:
            kept.rename(finished)
            return finished
        time.sleep(min(2*attempt,12))
    raise RuntimeError(f"Incomplete range {start}-{end}; retained verified byte-range prefix.")

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    saved=HERE/"HUB_TREE.json"
    if not saved.exists():
        raw=subprocess.check_output(["curl","-fsSL","--connect-timeout","15","--max-time","35",
              f"https://huggingface.co/api/models/{MODEL_ID}/tree/{REVISION}"])
        json.loads(raw)
        saved.write_bytes(raw)
    tree=json.loads(saved.read_text())
    item=next(x for x in tree if x["path"]=="model.safetensors")
    if item["size"]!=MODEL_BYTES or item["lfs"]["oid"]!=EXPECTED:
        raise RuntimeError("Unexpected checkpoint manifest")
    official.HUB=f"https://huggingface.co/{MODEL_ID}"
    official.HERE=HERE
    official.REVISION=REVISION
    for row in tree:
        if row["type"]=="file" and row["path"]!="model.safetensors" and not row["path"].startswith("."):
            official.fetch(row,DEST)
    path=DEST/"model.safetensors"
    if not path.exists():
        parts=DEST/"download_parts"
        parts.mkdir(exist_ok=True)
        chunk=16*1024**2
        ranges=[(low,min(low+chunk,MODEL_BYTES)-1) for low in range(0,MODEL_BYTES,chunk)]
        downloaded={}
        failures=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
            jobs={executor.submit(collect_range,low,high,parts):low for low,high in ranges}
            for job in concurrent.futures.as_completed(jobs):
                low=jobs[job]
                try:
                    downloaded[low]=job.result()
                except RuntimeError as err:
                    failures.append(str(err))
        if failures:
            raise RuntimeError("Outstanding ranges: "+"; ".join(failures))
        done=[downloaded[low] for low,_ in ranges]
        combined=DEST/"model.safetensors.assembling"
        with combined.open("wb") as out:
            for part in done:
                with part.open("rb") as handle:shutil.copyfileobj(handle,out,8*1024**2)
        if combined.stat().st_size!=MODEL_BYTES or digest_file(combined)!=EXPECTED:
            raise RuntimeError("Prequantized checkpoint SHA256 mismatch")
        combined.rename(path)
        for part in done:part.unlink()
        parts.rmdir()
    rows=[official.fetch(item,DEST)]
    for row in tree:
        if row["type"]=="file" and row["path"]!="model.safetensors" and not row["path"].startswith("."):
            rows.append(official.fetch(row,DEST))
    with (HERE/"MODEL_FILES.json").open("x") as out:
        json.dump({"model_id":MODEL_ID,"base_model_id":"Qwen/Qwen3-4B","revision":REVISION,
                  "native_path":str(DEST),"files":rows},out,indent=2)
    print("Pinned NF4 package verified.",flush=True)

if __name__=="__main__":
    main()

