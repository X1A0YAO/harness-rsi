"""Build a source manifest for explicitly selected files from an installed Pi tree."""
from pathlib import Path
import argparse
from .config import digest, need, save, validate_source


def snapshot(root, filenames):
    root = Path(root).resolve(strict=True)
    sources = {}
    for name in filenames:
        validate_source({name: ""})
        p = root/name
        need(p.resolve(strict=True) == p and p.is_file(), f"not a regular source file: {name}")
        need(p.suffix in (".js", ".mjs", ".cjs", ".ts", ".md"), "select runtime sources only")
        sources[name] = p.read_text(encoding="utf8")
    return validate_source(sources)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pi_root")
    p.add_argument("destination")
    p.add_argument("files", nargs="+")
    a = p.parse_args()
    files = snapshot(a.pi_root, a.files)
    save(a.destination, files)
    print(digest(files))
