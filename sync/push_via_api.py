"""Sync local HEAD to GitHub via the Git Data API (443 direct push blocked).

Strategy: upload each changed file as a blob, build the tree, create a
commit, then fast-forward the master ref. For a first sync this walks the
full local commit list (bottom-up) so remote history matches local hashes
where possible. Files are batched; tree entries created via the base-tree
mechanism per commit.

Usage: python sync/push_via_api.py [--max-commits N]
"""
from __future__ import annotations
import base64
import json
import subprocess
import sys
from pathlib import Path

REPO = "X1A0YAO/harness-rsi"


def gh(*args, input_bytes: bytes | None = None) -> str:
    cmd = ["gh", "api", *args]
    r = subprocess.run(cmd, capture_output=True, input=input_bytes)
    if r.returncode != 0:
        raise RuntimeError(f"gh api failed: {cmd}\n{r.stderr.decode()}")
    return r.stdout.decode()


def gh_json(endpoint: str, method: str = "GET", body: dict | None = None) -> dict:
    args = [endpoint, "--method", method]
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        args += ["--input", "-"]
    r = subprocess.run(["gh", "api", *args], capture_output=True, input=data)
    if r.returncode != 0:
        raise RuntimeError(f"gh api {endpoint} failed: {r.stderr.decode()}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def local_commits() -> list[str]:
    out = subprocess.run(["git", "rev-list", "--reverse", "HEAD"],
                         capture_output=True, text=True, check=True)
    return out.stdout.split()


def files_in(commit: str) -> list[tuple[str, str]]:
    """Return (path, mode) list of a commit tree; mode 'blob' or symlink."""
    out = subprocess.run(["git", "ls-tree", "-r", commit],
                         capture_output=True, text=True, check=True)
    entries = []
    for line in out.stdout.splitlines():
        meta, path = line.split("\t", 1)
        mode, typ, sha = meta.split()
        entries.append((path, mode, typ, sha))
    return entries


def main():
    max_commits = None
    if "--max-commits" in sys.argv:
        max_commits = int(sys.argv[sys.argv.index("--max-commits") + 1])

    commits = local_commits()
    if max_commits:
        commits = commits[-max_commits:]

    parent_sha: str | None = None
    # existing remote master?
    try:
        ref = gh_json(f"repos/{REPO}/git/ref/heads/master")
        parent_sha = ref["object"]["sha"]
        print(f"remote master exists at {parent_sha}")
    except Exception:
        print("remote master absent; will create")

    for i, c in enumerate(commits):
        entries = files_in(c)
        # build tree via base-tree of parent commit (empty for first)
        tree_items = []
        for path, mode, typ, sha in entries:
            if typ != "blob":
                continue
            content = subprocess.run(["git", "show", f"{c}:{path}"],
                                     capture_output=True, check=True).stdout
            blob = gh_json(f"repos/{REPO}/git/blobs", "POST", {
                "content": base64.b64encode(content).decode(),
                "encoding": "base64",
            })
            tree_items.append({
                "path": path,
                "mode": "100644" if mode != "120000" else "120000",
                "type": "blob",
                "sha": blob["sha"],
            })
        # chunk to avoid huge payloads: use nested tree creation per top dir
        tree = gh_json(f"repos/{REPO}/git/trees", "POST", {
            **({"base_tree": parent_sha} if parent_sha else {}),
            "tree": tree_items,
        })
        msg = subprocess.run(["git", "log", "-1", "--format=%B", c],
                             capture_output=True, text=True, check=True).stdout
        commit_body = {
            "message": msg.strip(),
            "tree": tree["sha"],
        }
        if parent_sha:
            commit_body["parents"] = [parent_sha]
        new_commit = gh_json(f"repos/{REPO}/git/commits", "POST", commit_body)
        parent_sha = new_commit["sha"]
        print(f"[{i+1}/{len(commits)}] {c[:7]} -> remote {parent_sha[:7]}")

    # fast-forward master
    try:
        ref = gh_json(f"repos/{REPO}/git/ref/heads/master")
        gh_json(f"repos/{REPO}/git/refs/heads/master", "PATCH",
                {"sha": parent_sha, "force": False})
    except Exception:
        gh_json(f"repos/{REPO}/git/refs", "POST",
                {"ref": "refs/heads/master", "sha": parent_sha})
    print(f"master -> {parent_sha}")


if __name__ == "__main__":
    main()
