"""Verify staged or committed Git blob bytes against the publication allowlist."""
import hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;DEST=ROOT/"sync/.publication-20261113"
ref=sys.argv[1] if len(sys.argv)>1 else ""
manifest=json.loads((DEST/"PUBLICATION_MANIFEST.json").read_text())
entries=manifest["files"]
specs=[f"{ref}:{r['path']}" for r in entries]
result=subprocess.run(["git","-C",str(DEST),"cat-file","--batch"],input=("\n".join(specs)+"\n").encode(),stdout=subprocess.PIPE,check=True).stdout
offset=0
for entry in entries:
    end=result.index(b"\n",offset);header=result[offset:end].split();assert len(header)==3 and header[1]==b"blob",(entry,header)
    size=int(header[2]);offset=end+1;blob=result[offset:offset+size];offset+=size+1
    assert len(blob)==entry["bytes"] and hashlib.sha256(blob).hexdigest()==entry["sha256"],entry["path"]
allowed={r["path"] for r in entries}|{".gitignore",".gitattributes","PUBLICATION_MANIFEST.json"}
if not ref:
    changed=subprocess.check_output(["git","-C",str(DEST),"diff","--cached","--name-only","-z"]).decode().strip("\0").split("\0")
    assert set(changed)<=allowed,set(changed)-allowed
    label="staged"
else:label=ref
receipt={"status":"PASS_GIT_BLOB_BYTES","ref":label,"verified_files":len(entries),"verified_bytes":sum(r["bytes"] for r in entries),"manifest_sha256":hashlib.sha256((DEST/"PUBLICATION_MANIFEST.json").read_bytes()).hexdigest()}
(ROOT/"paper/PUBLICATION_VERIFICATION.json").write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
