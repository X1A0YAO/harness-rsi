"""Hash all historical research files and cached model snapshot, excluding generated environments."""
import hashlib,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;OUT=Path(__file__).resolve().parent
skip={".git",".venv-round1",".venv-plots","__pycache__",".sync-tmp","round3_credit_assignment",".cache-round1"}
files=[]
for folder,dirs,names in os.walk(ROOT):
    dirs[:]=[d for d in dirs if d not in skip]
    files += [Path(folder)/n for n in names if n not in skip]
files+=list((ROOT/".cache-round1/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e").glob("*"))
result={}
for p in sorted(set(files)):
    if not p.is_file():continue
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    result[str(p.relative_to(ROOT))]={"sha256":h.hexdigest(),"bytes":p.stat().st_size}
phase=sys.argv[1]
if phase=="before":
    assert not (OUT/"history_before.json").exists()
    (OUT/"history_before.json").write_text(json.dumps(result,indent=2))
else:
    old=json.loads((OUT/"history_before.json").read_text());changes=[k for k,v in old.items() if result.get(k)!=v]
    (OUT/"history_after.json").write_text(json.dumps({"unchanged":not changes,"changes":changes,"files":result},indent=2))
    assert not changes,changes
print("HISTORY",phase,"PASS",len(result),"files",flush=True)
