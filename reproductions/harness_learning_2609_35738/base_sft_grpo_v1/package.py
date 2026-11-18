"""Collect an add-only publication and verify the compressed evidence."""
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adapted_grpo_rloo_v1"))
from common import ROOT, dump, read, sha

def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

def main():
    receipt = read(HERE / "EXIT.json")
    if not receipt["model_process_exited"]:
        raise RuntimeError("Worker exit unconfirmed")
    out = HERE / "publication"
    out.mkdir()
    sources = [p for p in sorted(HERE.rglob("*")) if p.is_file() and
               not any(seg in {"publication", "__pycache__"} for seg in p.relative_to(HERE).parts)
               and p.suffix not in {".safetensors", ".pt", ".pyc"}]
    archive = io.BytesIO()
    with gzip.GzipFile(fileobj=archive, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for path in sources:
                content = path.read_bytes()
                entry = tarfile.TarInfo(str(path.relative_to(HERE)))
                entry.mode = 0o644
                entry.size = len(content)
                tar.addfile(entry, io.BytesIO(content))
    contents = archive.getvalue()
    with tarfile.open(fileobj=io.BytesIO(contents), mode="r:gz") as check:
        assert len(check.getmembers()) == len(sources)
        for path in sources:
            stream = check.extractfile(str(path.relative_to(HERE)))
            assert stream.read() == path.read_bytes()
    parts = []
    for i,start in enumerate(range(0,len(contents),450_000)):
        path = out / f"evidence.tar.gz.part{i:03d}"
        path.write_bytes(contents[start:start+450_000])
        parts.append({"name":path.name, "sha256":sha(path), "bytes":path.stat().st_size})
    dump(out/"ARCHIVE.json", {"parts":parts,"members":len(sources),"archive_sha256":hashlib.sha256(contents).hexdigest(),
        "reassembly":"Concatenate parts in listed order in binary mode, verify archive_sha256, then open as tar.gz.",
        "weights":"Local adapter and optimizer checkpoint hashes are in OBSERVATIONS.json."})
    direct = [p for p in sources if p.parent == HERE and p.name not in {"TRAIN_DATA.json","TEST_DATA.json","TEACHER_PROMPT.json"}]
    direct += [p for p in (HERE/"execution").glob("*.json") if p.name in {
        "SFT_SCREENING.json","TRAINING_SEALED.json","GRPO_TRAINING.json","RESULTS.json","FAILURE.json","MODEL_IDENTITY.json"}]
    direct += list(out.iterdir())
    dump(out/"FILES.json", [{"path":str(p.relative_to(ROOT)), "bytes":p.stat().st_size, "git_sha":git_blob(p.read_bytes())}
                            for p in sorted(direct)])
    print(f"{len(sources)} verified evidence members, {len(parts)} upload parts, {len(direct)} public files.")

if __name__ == "__main__":
    main()

