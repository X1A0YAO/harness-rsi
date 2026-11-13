"""Overlay a finite research allowlist into the isolated publication clone; no Git/network mutation."""
import hashlib,json,re,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
DEST=ROOT/"sync/.publication-20261113"
assert (DEST/".git").is_dir()
git=["git","-c","core.autocrlf=true","-c","core.filemode=false","-C",str(DEST)]
assert subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip()=="ce460705bd8646b0106e03bdd58bc28aafb660c8"
old_manifest=DEST/"PUBLICATION_MANIFEST.json"
if old_manifest.exists():
    old=json.loads(old_manifest.read_text())
    assert old["expected_parent"]=="ce460705bd8646b0106e03bdd58bc28aafb660c8"
    assert all(hashlib.sha256((DEST/v["path"]).read_bytes()).hexdigest()==v["sha256"] for v in old["files"]),"Prepared snapshot changed outside this workflow"
else:
    assert not subprocess.check_output(git+["status","--porcelain"],text=True).strip()
fixed=["README.md","DIRECTORY_LAYOUT.md","harness_rsi_4060_smoke.py","harness_rsi_ppo_kl_pilot.py","harness_rsi_round3_credit.py","CODEX_FIRST_ROUND_HARNESS_RSI.md","CODEX_S_CLOO_PPO_CLIP_KL_PILOT.md","CODEX_ROUND3_CREDIT_ASSIGNMENT.md","sync/prepare_publication.py","sync/prepare_publication.sh","sync/verify_publication_snapshot.py"]
files=[ROOT/n for n in fixed]
for folder in ("round1_results","round2_ppo_kl_pilot","round3_credit_assignment","runs","paper"):
    files += [p for p in (ROOT/folder).rglob("*") if p.is_file() and not any(x in {".venv-plots",".git","__pycache__","adapter",".sync-tmp"} for x in p.relative_to(ROOT).parts)]
patterns=[rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----",rb"gh[pousr]_[A-Za-z0-9]{24,}",rb"github_pat_[A-Za-z0-9_]{24,}",rb"sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}"]
inventory=[]
for p in sorted(set(files)):
    relative=p.relative_to(ROOT)
    if relative.as_posix()=="paper/PUBLICATION_PREPARED.json":continue
    assert p.suffix.lower() not in {".safetensors",".pt",".pth",".bin",".ckpt",".pem",".key"}
    assert not any(x.startswith(".env") or x.lower() in {"credentials","secrets"} for x in relative.parts)
    data=p.read_bytes()
    if p.suffix.lower() not in {".png",".jpg",".pdf"}:
        assert not any(re.search(pattern,data) for pattern in patterns),f"Credential-shaped text: {relative}"
    assert len(data)<20*1024*1024,(relative,"unexpected large artifact")
    target=DEST/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    assert hashlib.sha256(target.read_bytes()).digest()==hashlib.sha256(data).digest()
    inventory.append({"path":relative.as_posix(),"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()})
# Keep existing remote exclusions and add the finite local-artifact exclusions.
ignore=DEST/".gitignore";text=ignore.read_text()
for line in (ROOT/".gitignore").read_text().splitlines()+["**/adapter/","**/.venv-plots/","sync/.publication*/"]:
    if line and line not in text.splitlines():text+="\n"+line+"\n"
ignore.write_text(text)
(DEST/".gitattributes").write_text("# Preserve frozen research artifact bytes and SHA256 across Windows/WSL.\n* -text\n")
receipt={"status":"PREPARED_AND_BYTE_VERIFIED","repository":"X1A0YAO/harness-rsi","target_branch":"master","expected_parent":"ce460705bd8646b0106e03bdd58bc28aafb660c8","files":inventory,"total_bytes":sum(v["bytes"] for v in inventory),"no_model_cache_or_adapters":True,"credential_pattern_scan":"PASS","local_worktree_index_untouched":True}
(DEST/"PUBLICATION_MANIFEST.json").write_text(json.dumps(receipt,indent=2))
(ROOT/"paper/PUBLICATION_PREPARED.json").write_text(json.dumps({k:v for k,v in receipt.items() if k!="files"},indent=2))
print("PREPARED",len(inventory),"files",receipt["total_bytes"],"bytes; no Git refs/index changed by this script")
