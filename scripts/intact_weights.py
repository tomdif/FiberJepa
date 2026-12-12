"""Download and verify public task-specific INTACT checkpoints for comparison."""

import hashlib
import tarfile
from pathlib import Path

import requests

BASE = "https://huggingface.co/INTACT-JEPA/INTACT/resolve/main/INTACT/"
OUT = Path("data/intact")


def fetch(seed):
    name = f"intact-goal-e1-single-seed{seed}.tar.gz"
    p = OUT / name
    sha = [
        s.split()[0]
        for s in requests.get(BASE + "SHA256SUMS", timeout=30).text.splitlines()
        if name in s
    ][0]
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        with requests.get(BASE + name, stream=True, timeout=(20, 120)) as r, p.open("wb") as f:
            r.raise_for_status()
            for b in r.iter_content(1 << 20):
                f.write(b)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == sha
    with tarfile.open(p) as ar:
        for m in ar.getmembers():
            if m.isfile() and m.name.endswith((".pt", ".yaml", ".json")):
                ar.extract(m, OUT / filter_name(seed), filter="data")
    print(name, sha, flush=True)


def filter_name(seed):
    return "s" + str(seed)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for s in (0, 42, 3072):
        fetch(s)
