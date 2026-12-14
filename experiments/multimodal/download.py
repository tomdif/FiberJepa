"""Retrieve pinned, public training inputs and verify each object before use."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

MANIFEST = Path("benchmarks/multimodal/libero.json")
SPEECH = "speech_commands_v0.02.tar.gz"
WAV_SHA = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def catalog(which, root):
    if which in ("speech", "all"):
        yield (
            "https://storage.googleapis.com/download.tensorflow.org/data/" + SPEECH,
            root / SPEECH,
            2428923189,
            WAV_SHA,
        )
    if which in ("libero", "all"):
        meta = json.loads(MANIFEST.read_text())
        assert (
            meta["repository"] == "HuggingFaceVLA/libero"
            and meta["revision"] == "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
        )
        for f, (size, h) in meta["files"].items():
            if not f.startswith(("data/chunk-000/file-", "meta/")) or ".." in Path(f).parts:
                raise ValueError("Unexpected relative path")
            url = f"https://huggingface.co/datasets/{meta['repository']}/resolve/{meta['revision']}/{f}"
            yield url, root / "libero" / f, size, h


def fetch(record, check):
    url, dest, size, expected = record
    if dest.exists():
        if dest.stat().st_size != size or digest(dest) != expected:
            raise ValueError(f"Existing local data mismatch at {dest}")
        return
    if check:
        raise FileNotFoundError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + ".partial")
    for attempt in range(6):
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as r:
                r.raise_for_status()
                h = hashlib.sha256()
                with temp.open("wb") as f:
                    for buf in r.iter_content(1024**2):
                        h.update(buf)
                        f.write(buf)
                        if f.tell() > size:
                            raise ValueError("Response larger than expected")
            if temp.stat().st_size != size or h.hexdigest() != expected:
                raise ValueError("Digest mismatch")
            temp.replace(dest)
            return
        except (requests.RequestException, ValueError) as err:
            if attempt == 5:
                raise RuntimeError(f"Download failed at {dest} ({type(err).__name__})") from None
            time.sleep(2**attempt)


def run(which, root, workers, check):
    if not 1 <= workers <= 8:
        raise ValueError("Choose between one and eight downloads")
    todo = list(catalog(which, root))
    print(len(todo), "files", sum(x[2] for x in todo), "bytes", flush=True)
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(fetch, x, check) for x in todo]
        for i, f in enumerate(as_completed(jobs), 1):
            if f.exception():
                errors.append(str(f.exception()))
                print(errors[-1], flush=True)
            if i % 10 == 0 or i == len(todo):
                print(i - len(errors), "verified of", len(todo), flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} files failed integrity checks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("which", choices=("speech", "libero", "all"))
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
