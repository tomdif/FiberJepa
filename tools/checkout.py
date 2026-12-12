"""Check out pinned public dependencies without changing an existing working tree."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SOURCES = json.loads((BASE / "configs/sources.json").read_text())


def git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    return subprocess.check_output(["git", *args], cwd=cwd, env=env, text=True).strip()


def validate(name: str, root: Path):
    target = root / name
    if git(target, "rev-parse", "--show-toplevel") != str(target.resolve()):
        raise ValueError(f"{target} is not an independent checkout")
    revision = git(target, "rev-parse", "HEAD")
    if revision != SOURCES[name]["revision"] or git(target, "status", "--porcelain", "-uno"):
        raise ValueError(
            f"{target} has a different revision or local edits. No files were changed."
        )
    print(f"Verified {name} at {revision}")


def checkout(name: str, root: Path):
    target = root / name
    root.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        spec = SOURCES[name]
        url, rev = spec["url"], spec["revision"]
        if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", url):
            raise ValueError("Unexpected upstream host or path")
        if not re.fullmatch("[0-9a-f]{40}", rev):
            raise ValueError("Expected a complete commit ID")
        with tempfile.TemporaryDirectory(dir=root) as folder:
            tmp = Path(folder) / name
            tmp.mkdir()
            git(tmp, "init", "--quiet")
            git(tmp, "remote", "add", "origin", url)
            git(tmp, "fetch", "--quiet", "--depth=1", "origin", rev)
            git(tmp, "checkout", "--quiet", "--detach", rev)
            tmp.rename(target)
    validate(name, root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("projects", nargs="+", choices=sorted(SOURCES))
    p.add_argument("--root", default=BASE / "research", type=Path)
    p.add_argument("--check-only", action="store_true")
    opts = p.parse_args()
    for name in opts.projects:
        (validate if opts.check_only else checkout)(name, opts.root)
