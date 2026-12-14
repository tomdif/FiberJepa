"""Fetch only public play trajectories, including a subset of the 100M extension."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

BASE = "https://rail.eecs.berkeley.edu/datasets/ogbench/"
FOLDER = Path("data/multi")
SHA = json.loads(Path("configs/multi-data.json").read_text())
NAMES = {2: "double", 3: "triple", 4: "quadruple"}


def fetch(count, split, part=0):
    if count == 8:
        name = f"cube-octuple-play-v0-{part:03}" + ("-val" if split == "val" else "") + ".npz"
        spec = {"url": BASE + "cube-octuple-play-100m-v0/" + name, "name": name}
    else:
        if count not in NAMES:
            raise ValueError("Expected 2, 3, 4 or 8 cubes")
        name = f"cube-{NAMES[count]}-play-v0" + ("-val" if split == "val" else "") + ".npz"
        if name not in SHA:
            raise ValueError("Missing dataset checksum for " + name)
        spec = {"name": name, "url": BASE + name}
    p = FOLDER / spec["name"]
    if p.name != spec["name"] or not spec["url"].startswith(BASE):
        raise ValueError("Unexpected OGBench source")
    tmp = p.with_suffix(".partial")
    if not p.exists():
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--retry",
                "8",
                "--retry-all-errors",
                "-C",
                "-",
                "-o",
                str(tmp),
                spec["url"],
            ],
            check=True,
        )
    candidate = p if p.exists() else tmp
    with candidate.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if spec["name"] in SHA and digest != SHA[spec["name"]]:
        raise IOError(f"Checksum mismatch for {spec['name']}")
    import zipfile

    with zipfile.ZipFile(candidate) as f:
        if not {"qpos.npy", "qvel.npy", "observations.npy"}.issubset(f.namelist()):
            raise IOError("archive lacks required arrays")
    if candidate == tmp:
        tmp.replace(p)
    print(digest, p, p.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", nargs="+", type=int, choices=(*NAMES, 8), default=[2, 3, 4, 8])
    parser.add_argument("--part", type=int, default=0)
    opt = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    for n in opt.count:
        for split in ("val", "train"):
            fetch(n, split, opt.part)
