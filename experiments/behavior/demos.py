"""Fetch and hash only the public radio demonstrations, separate from scene assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_url

REPO = "behavior-1k/2026-challenge-demos"
REV = "4f50b44796641a4d526a19d9aeadc8aa51e2f2c2"
TASK = "turning_on_radio"
EPISODES = "meta/episodes/chunk-000/file-000.parquet"
META = ["meta/tasks.parquet", "meta/info.json", EPISODES]


def verify(path, entry):
    if path.stat().st_size != entry.size:
        raise ValueError(f"Size differs for {entry.path}")
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if entry.lfs:
        if sha != entry.lfs.sha256:
            raise ValueError(f"LFS digest differs for {entry.path}")
    else:
        contents = path.read_bytes()
        git_object = f"blob {len(contents)}\0".encode() + contents
        if hashlib.sha1(git_object, usedforsecurity=False).hexdigest() != entry.blob_id:
            raise ValueError(f"Git blob differs for {entry.path}")
    return dict(bytes=entry.size, sha256=sha)


def fetch(root, entry):
    path = root / entry.path
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        url = hf_hub_url(REPO, entry.path, repo_type="dataset", revision=REV)
        temp = path.with_suffix(".part")
        for attempt in range(5):
            try:
                with requests.get(url, stream=True, timeout=(20, 240)) as result:
                    result.raise_for_status()
                    with temp.open("wb") as f:
                        for block in result.iter_content(1 << 20):
                            f.write(block)
                verify(temp, entry)
                os.replace(temp, path)
                break
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise OSError(f"Download failed for {entry.path}") from None
                time.sleep(2**attempt)
    result = verify(path, entry)
    print("Verified", entry.path, result["bytes"], flush=True)
    return entry.path, result


def paths(root):
    task_names = pq.read_table(root / "meta/tasks.parquet").to_pylist()
    if not any(i["task_index"] == 0 and i["task"] == TASK for i in task_names):
        raise ValueError("Task 0 changed")
    episodes = pq.read_table(root / EPISODES).to_pylist()
    if [e["episode_index"] for e in episodes] != list(range(200)):
        raise ValueError("Unexpected episode order")
    info = json.loads((root / "meta/info.json").read_text())
    videos = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    files = set()
    for episode in episodes:
        if episode["tasks"] != [TASK]:
            raise ValueError("This script fetches one task only")
        for stream in ["data", *[f"videos/{key}" for key in videos]]:
            fmt = info["data_path" if stream == "data" else "video_path"]
            chunk = episode[stream + "/chunk_index"]
            if chunk != 0:
                raise ValueError("Unexpected chunk")
            name = fmt.format(
                video_key=stream.removeprefix("videos/"),
                chunk_index=chunk,
                file_index=episode[stream + "/file_index"],
            )
            files.add(name)
    return sorted(files)


def download(root):
    api = HfApi(token=False)
    manifest = {}
    for group in (META, None):
        names = group or paths(root)
        entries = api.get_paths_info(REPO, paths=names, repo_type="dataset", revision=REV)
        if sorted(e.path for e in entries) != sorted(names):
            raise ValueError("Unexpected repository listing")
        with ThreadPoolExecutor(4) as pool:
            manifest.update(pool.map(lambda e: fetch(root, e), entries))
    out = dict(dataset=REPO, revision=REV, task=TASK, files=manifest)
    (root / "radio.json").write_text(json.dumps(out, sort_keys=True, indent=2) + "\n")
    print("Verified", len(manifest), "files,", sum(m["bytes"] for m in manifest.values()), "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("demos"))
    download(parser.parse_args().root)
