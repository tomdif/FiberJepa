"""Read only pinned public camera files and verify each against repository SHA-256."""

import json
import subprocess
import urllib.request
from pathlib import Path

from .omni_v12_cache import file_digest, save_json

ROOT = Path("scratch/v12_camera_holdout")
SMALL = "droid_100"
FULL = "droid_1.0.1"
REF = {SMALL: "87301a2d2e99340e2010c9ef0f1d8e780b08aaf9", FULL: "71da9dcba338f53889907ac5762a2ebc6c2e55ff"}
WRIST = "videos/observation.images.wrist_image_left/chunk-000/file-000.mp4"
INDEX = "meta/episodes/chunk-000/file-004.parquet"


def catalog(name):
    revision = REF[name]
    path = ROOT / (name + ".json")
    ROOT.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with urllib.request.urlopen(
            f"https://huggingface.co/api/datasets/lerobot/{name}/tree/{revision}?recursive=true&limit=1000",
            timeout=45,
        ) as reply:
            files = json.load(reply)
        save_json(
            path,
            dict(
                name=name,
                revision=revision,
                files={v["path"]: dict(sha=v["lfs"]["oid"], bytes=v["size"]) for v in files if "lfs" in v},
            ),
        )
    spec = json.loads(path.read_text())
    assert spec["revision"] == revision and spec["name"] == name
    return spec["files"]


def fetch(name, key):
    assert name in REF and key.startswith(("videos/", "data/", "meta/episodes/")) and ".." not in key
    spec = catalog(name)[key]
    out = ROOT / name / key
    out.parent.mkdir(exist_ok=True, parents=True)

    def valid(p):
        return p.exists() and p.stat().st_size == spec["bytes"] and file_digest(p) == spec["sha"]

    if out.exists():
        assert valid(out)
        return out
    tmp = out.with_suffix(out.suffix + ".partial")
    source = f"https://huggingface.co/datasets/lerobot/{name}/resolve/{REF[name]}/{key}"
    for repeat in range(4):
        if valid(tmp):
            break
        flag = ["--continue-at", "-"] if tmp.exists() and tmp.stat().st_size else []
        result = subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--silent",
                "--connect-timeout",
                "15",
                "--speed-time",
                "50",
                "--speed-limit",
                "1024",
                "--max-time",
                "460",
                "--retry",
                "2",
                *flag,
                "--output",
                str(tmp),
                source + f"?download=true&revision_check={repeat}",
            ]
        )
        print(
            key,
            "attempt",
            repeat + 1,
            result.returncode,
            tmp.stat().st_size if tmp.exists() else 0,
            flush=True,
        )
        if not result.returncode:
            break
    assert valid(tmp)
    tmp.rename(out)
    return out


def prepare():
    import pyarrow.parquet as pq

    wrist = fetch(SMALL, WRIST)
    print("wrist", wrist.stat().st_size, flush=True)
    index = fetch(FULL, INDEX)
    tab = pq.read_table(
        index,
        columns=[
            "episode_index",
            "length",
            "data/file_index",
            "videos/observation.images.exterior_1_left/file_index",
            "videos/observation.images.wrist_left/file_index",
        ],
    )
    for k in tab.column_names:
        print(k, tab[k][0].as_py(), tab[k][-1].as_py(), flush=True)


if __name__ == "__main__":
    prepare()
