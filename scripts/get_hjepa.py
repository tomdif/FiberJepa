"""Fetch released H-JEPA task panels, with SHA256 from the dataset release."""

import argparse
import hashlib
from pathlib import Path

import requests

FILES = {
    "pusht": (
        "pusht/goal_offset_75_val.pt",
        "588e8db4a6be13e41f00b83332906ac91bc6fda8e3e211a06c8a31431b0d0742",
    ),
    "cube": (
        "ogbench/goal_offset_20_pickup_val.pt",
        "8880d7d72f0d044dcc3df0deab162f2488ff603a4cb01d472c5272d80a01a5e7",
    ),
    "fourroom": (
        "fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt",
        "c2942918f7f6484de3b58f26023a8a49349da8d4bc82bb293e7347699c5f52ba",
    ),
    "ant": (
        "ant/expert_grid_d3_n50.pt",
        "72325de082844e0fb85459ae970c2197dd9030edb1bab3891be9a18d465f4362",
    ),
}


def download(task):
    name, ck = FILES[task]
    url = "https://huggingface.co/datasets/jepa-world-models/h-jepa/resolve/main/eval_trajs/" + name
    path = Path("data/hjepa") / name
    path.parent.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    if not path.exists():
        tmp = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=(20, 120)) as res, tmp.open("wb") as f:
            res.raise_for_status()
            for b in res.iter_content(1 << 20):
                digest.update(b)
                f.write(b)
        if digest.hexdigest() != ck:
            raise IOError("Unexpected SHA256 for " + name)
        tmp.replace(path)
    else:
        with path.open("rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                digest.update(b)
        if digest.hexdigest() != ck:
            raise IOError("Unexpected SHA256 for " + name)
    print(path, digest.hexdigest(), flush=True)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=FILES, nargs="+")
    for t in p.parse_args().task:
        download(t)
