"""Package the logged experiment, keeping the initial adapter snapshot local."""
import gzip
import hashlib
import io
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adapted_grpo_rloo_v1"))
from common import ROOT, dump, read, sha

def main():
    if not read(HERE / "EXIT.json")["model_process_exited"]:
        raise RuntimeError("Worker exit unconfirmed")
    publication = HERE / "publication"
    publication.mkdir()
    sources = [p for p in sorted(HERE.rglob("*")) if p.is_file() and
               not {"__pycache__","publication"}.intersection(p.relative_to(HERE).parts)
               and p.suffix not in {".pyc",".pt",".safetensors"}]
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for p in sources:
                blob = p.read_bytes()
                member = tarfile.TarInfo(p.relative_to(HERE).as_posix())
                member.size = len(blob)
                member.mode = 0o644
                archive.addfile(member, io.BytesIO(blob))
    contents = buffer.getvalue()
    with tarfile.open(fileobj=io.BytesIO(contents), mode="r:gz") as archive:
        assert len(archive.getmembers()) == len(sources)
        assert all(archive.extractfile(p.relative_to(HERE).as_posix()).read() == p.read_bytes() for p in sources)
    parts = []
    for index, offset in enumerate(range(0,len(contents),450000)):
        p = publication / f"evidence.tar.gz.part{index:03d}"
        p.write_bytes(contents[offset:offset+450000])
        parts.append({"file":p.name,"bytes":p.stat().st_size,"sha256":sha(p)})
    binary = HERE/"execution/initial_fresh_adapter.pt"
    dump(publication/"ARCHIVE.json", {"parts":parts,"members":len(sources),
         "archive_sha256":hashlib.sha256(contents).hexdigest(),
         "reassembly":"Concatenate parts in order, check archive_sha256, and open the result as tar.gz.",
         "local_adapter_snapshot": {"path":str(binary.relative_to(HERE)),"sha256":sha(binary)}
                                   if binary.exists() else None})
    direct = [p for p in sources if p.parent == HERE or
              (p.parent.name == "execution" and (p.name in {"RESULTS.json","FAILURE.json","seed.py","INPUTS.json"}
               or p.suffix==".diff" or p.name.endswith(("_result.json","_message_diff.json")) or (p.name.startswith(("local_","glm_")) and p.suffix==".py")))]
    direct.extend(sorted(publication.iterdir()))
    inventory = []
    for p in direct:
        data = p.read_bytes()
        inventory.append({"path":p.relative_to(ROOT).as_posix(), "bytes":len(data),
                          "git_sha":hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()})
    dump(publication/"FILES.json", inventory)
    print(f"Verified {len(sources)} log/code members and {len(parts)} archive parts")

if __name__ == "__main__":
    main()
