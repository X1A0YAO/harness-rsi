"""Read-only hashes of earlier experiments, model files and original entry point."""
import hashlib,json,sys
from pathlib import Path
root=Path(__file__).resolve().parent.parent
out=root/"round2_ppo_kl_pilot"
files=[root/"harness_rsi_4060_smoke.py"]
for folder in (root/"round1_results",root/"runs"):
    files += [p for p in folder.rglob("*") if p.is_file() and ".sync-tmp" not in p.parts and "__pycache__" not in p.parts]
snapshot=root/".cache-round1/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
files+=list(snapshot.glob("*"))
result={}
for p in sorted(set(p for p in files if p.is_file())):
    h=hashlib.sha256()
    with p.open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):h.update(chunk)
    result[str(p.relative_to(root))]={"sha256":h.hexdigest(),"bytes":p.stat().st_size}
phase=sys.argv[1]
if phase=="before":
    target=out/"preservation_before.json"
    assert not target.exists()
    target.write_text(json.dumps(result,indent=2))
else:
    before=json.loads((out/"preservation_before.json").read_text())
    changes=[name for name,value in before.items() if result.get(name)!=value]
    (out/"preservation_after.json").write_text(json.dumps({"unchanged":not changes,"changes":changes,"files":result},indent=2))
    assert not changes,changes
print("PRESERVATION",phase,"PASS",len(result),"files")
