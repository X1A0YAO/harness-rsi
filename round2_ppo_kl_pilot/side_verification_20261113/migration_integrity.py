"""Hash frozen research assets around a directory-only move; excludes virtualenvs."""
import hashlib
import json
import os
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent
excluded={".venv-round1",".venv-plots",".cache-round1",".git","__pycache__",".sync-tmp"}
files=[]
for directory,dirs,names in os.walk(root):
    dirs[:]=[name for name in dirs if name not in excluded and not Path(directory,name).is_symlink()]
    for name in names:
        if name.startswith("MIGRATION") or name=="DIRECTORY_LAYOUT.md":continue
        p=Path(directory,name)
        if p.is_file():files.append(p)
protected=json.loads((root/"round2_ppo_kl_pilot/preservation_after.json").read_text())
assert protected["unchanged"]
for relative in protected["files"]:
    if relative.startswith(".cache-round1/"):files.append(root/relative)
def hash_file(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):h.update(chunk)
    return {"bytes":path.stat().st_size,"sha256":h.hexdigest()}
values={str(p.relative_to(root)).replace("\\","/"):hash_file(p) for p in sorted(set(files))}
phase=sys.argv[1]
if phase=="before":
    target=out/"MIGRATION_ASSETS_BEFORE.json"
    assert not target.exists()
    target.write_text(json.dumps({"root":str(root),"files":values},indent=2))
    print("MIGRATION ASSET SNAPSHOT",len(values),"files")
else:
    before=json.loads((out/"MIGRATION_ASSETS_BEFORE.json").read_text())
    changes=[name for name,value in before["files"].items() if values.get(name)!=value]
    result={"old_root":before["root"],"new_root":str(root),"unchanged":not changes,
        "checked_original_files":len(before["files"]),"changes":changes,
        "newly_present_files":sorted(set(values)-set(before["files"])),
        "excluded":"virtual environments, Git internals and generated cache/bytecode; cache snapshot model files explicitly included"}
    target=out/"MIGRATION_ASSETS_AFTER.json"
    assert not target.exists()
    target.write_text(json.dumps(result,indent=2))
    assert not changes,changes
    print("MIGRATION ASSET INTEGRITY PASS",len(before["files"]),"original files")
