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


def gh_json(endpoint: str, method: str = "GET", body: dict | None = None,
            retries: int = 4) -> dict:
    args = [endpoint, "--method", method]
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        args += ["--input", "-"]
    import time
    last = None
    total_tries = retries
    for attempt in range(total_tries):
        r = subprocess.run(["gh", "api", *args], capture_output=True, input=data)
        if r.returncode == 0:
            return json.loads(r.stdout) if r.stdout.strip() else {}
        last = r.stderr.decode()
        # connection-reset storms: exponential backoff up to 60s
        time.sleep(min(60, 3 * (2 ** attempt)))
    raise RuntimeError(f"gh api {endpoint} failed after {total_tries}: {last}")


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

    # bootstrap commit exists on remote main (contents API); force-sync our
    # master history on top of it by using its sha as the first parent's
    # base is impossible (unrelated histories) -- instead we create our own
    # root chain and force-update the ref at the end.
    parent_sha: str | None = None
    # resume support: if remote master already exists, skip local commits
    # already present (match by commit message of HEAD chain).
    try:
        refs = gh_json(f"repos/{REPO}/git/matching-refs/heads/master")
        remote_head = refs[0]["object"]["sha"] if refs else None
        if remote_head is None:
            raise RuntimeError("no master ref")
        remote_msg = gh_json(
            f"repos/{REPO}/git/commits/{remote_head}")["commit"]["message"]
        # find how many of our commits (tail) are already pushed by matching
        # messages from the end
        msgs = subprocess.run(
            ["git", "log", "--reverse", "--format=%s", "HEAD"],
            capture_output=True, text=True, encoding="utf-8",
            check=True).stdout.splitlines()
        done = 0
        for m in msgs:
            if m.strip() == remote_msg.strip():
                done = msgs.index(m) + 1
                break
        if done:
            # fetch remote commits as parents chain: simplest correct resume
            # is to continue appending after remote head using it as parent.
            parent_sha = remote_head
            commits = commits[done:]
            print(f"resuming after '{remote_msg[:40]}' ({done} done, "
                  f"{len(commits)} to go)")
    except Exception as e:
        print(f"fresh start ({e.__class__.__name__})")

    for i, c in enumerate(commits):
        entries = files_in(c)
        # On an empty repo the blobs endpoint 409s; the trees endpoint with
        # inline `content` works. So we put file contents inline in the tree
        # items (base64 not supported inline; use raw text, files are small).
        tree_items = []
        for path, mode, typ, sha in entries:
            if typ != "blob":
                continue
            content = subprocess.run(["git", "show", f"{c}:{path}"],
                                     capture_output=True, check=True).stdout
            try:
                text = content.decode("utf-8")
                is_text = True
            except UnicodeDecodeError:
                is_text = False
            if is_text:
                tree_items.append({
                    "path": path,
                    "mode": "100644" if mode != "120000" else "120000",
                    "type": "blob",
                    "content": text,
                })
            else:
                blob = gh_json(f"repos/{REPO}/git/blobs", "POST", {
                    "content": base64.b64encode(content).decode(),
                    "encoding": "base64",
                }, retries=8)
                tree_items.append({
                    "path": path,
                    "mode": "100644",
                    "type": "blob",
                    "sha": blob["sha"],
                })
        # GitHub tree API rejects entries whose content exceeds ~
        # manageable size in one request; chunk into multiple tree POSTs
        # using base_tree chaining.
        CHUNK = 40
        tree_sha: str | None = None
        for s in range(0, len(tree_items), CHUNK):
            body = {
                "tree": tree_items[s:s + CHUNK],
            }
            if tree_sha is not None:
                body["base_tree"] = tree_sha
            elif parent_sha:
                body["base_tree"] = parent_sha
            tree = gh_json(f"repos/{REPO}/git/trees", "POST", body,
                           retries=10)
            tree_sha = tree["sha"]
        msg = subprocess.run(["git", "log", "-1", "--format=%B", c],
                             capture_output=True, text=True,
                             encoding="utf-8", check=True).stdout or ""
        commit_body = {
            "message": msg.strip(),
            "tree": tree_sha,
        }
        if parent_sha:
            commit_body["parents"] = [parent_sha]
        new_commit = gh_json(f"repos/{REPO}/git/commits", "POST", commit_body)
        parent_sha = new_commit["sha"]
        print(f"[{i+1}/{len(commits)}] {c[:7]} -> remote {parent_sha[:7]}")

    # create/force-update master to our root chain (bootstrap commit on
    # main becomes an unrelated orphan; default branch set to master)
    updated = False
    # NOTE: use the matching-refs endpoint for reads (singular ref path can
    # 404 intermittently behind flaky networks) and PATCH via /git/refs/heads
    try:
        gh_json(f"repos/{REPO}/git/refs/heads/master", "PATCH",
                {"sha": parent_sha, "force": True}, retries=10)
        updated = True
    except Exception as e1:
        try:
            gh_json(f"repos/{REPO}/git/refs", "POST",
                    {"ref": "refs/heads/master", "sha": parent_sha})
            updated = True
        except Exception as e2:
            if "already exists" in str(e2):
                gh_json(f"repos/{REPO}/git/refs/heads/master", "PATCH",
                        {"sha": parent_sha, "force": True}, retries=10)
                updated = True
            else:
                raise
    print(f"master -> {parent_sha} (updated={updated})")
    gh_json(f"repos/{REPO}", "PATCH", {"default_branch": "master"})
    print("default branch set to master")


if __name__ == "__main__":
    main()
