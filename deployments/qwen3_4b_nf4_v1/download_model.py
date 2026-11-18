"""Download the exact official model revision to a resumable, native WSL cache."""
import concurrent.futures
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
DEST = Path("/home/lxy/harness-rsi-models/Qwen3-4B") / REVISION
HUB = f"https://huggingface.co/{MODEL_ID}"

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda:handle.read(8*1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def fetch(item, directory):
    name = item["path"]
    destination = directory/name
    partial = directory/(name+".partial")
    expected_size = item["size"]
    expected_sha = item.get("lfs",{}).get("oid")
    def verify(path):
        if path.stat().st_size != expected_size:
            raise RuntimeError(f"Byte size mismatch: {name}")
        checksum = sha256(path)
        if expected_sha and checksum != expected_sha:
            raise RuntimeError(f"Official LFS SHA256 mismatch: {name}")
        if not expected_sha:
            raw=path.read_bytes()
            ref=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
            if ref!=item["oid"]:
                raise RuntimeError(f"Official Git blob mismatch: {name}")
        return {"name":name,"bytes":expected_size,"sha256":checksum,"official_lfs_sha256":expected_sha}

    if destination.exists():
        return verify(destination)
    url=f"{HUB}/resolve/{REVISION}/{name}?download=true"
    log=HERE/f"{name}.download.log"
    with log.open("a") as trace:
        for attempt in range(1,4):
            if not partial.exists() or partial.stat().st_size != expected_size:
                start=time.monotonic()
                trace.write(f"attempt={attempt} prior_bytes={partial.stat().st_size if partial.exists() else 0}\n")
                trace.flush()
                proc=subprocess.run(["curl","--fail","--location","--continue-at","-",
                              "--connect-timeout","20","--speed-limit","32768","--speed-time","45",
                              "--max-time","1500","--silent","--show-error",
                              "--output",str(partial),url],stdout=trace,stderr=trace)
                trace.write(f"exit={proc.returncode} elapsed_seconds={time.monotonic()-start:.1f}\n")
                trace.flush()
                if proc.returncode and (not partial.exists() or partial.stat().st_size != expected_size):
                    time.sleep(attempt)
                    continue
            row=verify(partial)
            partial.rename(destination)
            print(f"Verified {name} ({expected_size} bytes)",flush=True)
            return row
    raise RuntimeError(f"Download exhausted attempts for {name}; partial retained")

def main():
    directory=Path(os.environ.get("QWEN4B_DOWNLOAD_ROOT") or DEST)
    directory.mkdir(parents=True,exist_ok=True)
    saved=HERE/"HUB_TREE.json"
    if saved.exists():
        metadata=json.loads(saved.read_text())
    else:
        data=subprocess.check_output(["curl","-fsSL","--connect-timeout","15","--max-time","45",
          f"https://huggingface.co/api/models/{MODEL_ID}/tree/{REVISION}"])
        metadata=json.loads(data)
        saved.write_bytes(data)
    items=[row for row in metadata if row["type"]=="file" and not row["path"].startswith(".")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(lambda item:fetch(item,directory),items))
    with (HERE/"MODEL_FILES.json").open("x") as out:
        json.dump({"model_id":MODEL_ID,"revision":REVISION,"native_path":str(directory),"files":rows},out,indent=2)

if __name__=="__main__":
    main()

