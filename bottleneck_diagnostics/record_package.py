"""Record the validated pending-review package without model imports."""
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from .contract import ROOT, PLAN, load_plan, sha


def main():
    load_plan()
    folder = Path(__file__).resolve().parent
    environment = {"python": sys.version, "packages": {p: importlib.metadata.version(p) for p in ("torch", "numpy")},
                   "GPU_runtime_imported": "bottleneck_diagnostics.runtime" in sys.modules,
                   "torch_imported_here": "torch" in sys.modules, "scope": "metadata only"}
    assert not environment["GPU_runtime_imported"] and not environment["torch_imported_here"]
    (folder/"validation_20261113_a/ENVIRONMENT.json").write_text(json.dumps(environment, indent=2))
    selected = [ROOT/"harness_rsi_bottleneck_diagnostics.py", ROOT/"README.md"]
    selected += [p for p in folder.rglob("*") if p.is_file() and p.suffix in {".py", ".sh", ".md", ".json", ".log"}
                 and "__pycache__" not in p.parts and p.name != "PACKAGE_MANIFEST.json"]
    manifest = {"status": "CPU_VALIDATED_GPU_PENDING_REVIEW", "new_model_updates": 0,
                "contract_sha256": sha(PLAN), "scope": "seed42;98updates including2gates;1800seconds max if approved",
                "files": [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size,
                           "sha256": sha(p)} for p in sorted(set(selected))]}
    (folder/"PACKAGE_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k,v in manifest.items() if k!="files"}, indent=2))


if __name__ == "__main__":
    main()
