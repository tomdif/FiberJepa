"""Fetch official checkpoints at one pinned revision with independently recorded LFS digests."""

import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INFO = json.loads(Path(__file__).with_name("hjepa_weights.json").read_text())
BASE = Path("data/hjepa/ckpts")
BEST = {"pusht": "hjepa_l2", "cube": "hjepa_l4", "ant": "hjepa_l3", "fourroom": "hjepa_l3"}


def fetch(k):
    file = BASE / k
    assert re.fullmatch(r"[a-z0-9_]+/[a-z0-9_]+/seed[0-9]+/[a-z0-9_]+\.(pt|ckpt)", k)
    temp = file.with_suffix(".partial")
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        url = (
            "https://huggingface.co/jepa-world-models/h-jepa/resolve/" + INFO["revision"] + "/" + k
        )
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "--retry-all-errors",
                "--connect-timeout",
                "15",
                "--speed-time",
                "80",
                "--speed-limit",
                "1024",
                "-C",
                "-",
                "-o",
                str(temp),
                url,
            ],
            check=True,
        )
    with open(file if file.exists() else temp, "rb") as f:
        code = hashlib.file_digest(f, "sha256").hexdigest()
    if code != INFO["files"][k]:
        raise ValueError(f"checksum failure {k}")
    if not file.exists():
        temp.replace(file)
    print("verified", k, flush=True)
    return file


def group(name):
    files = []
    for path in sorted(INFO["files"]):
        env, name_model, seed, base = path.split("/")
        kind = name_model[len(env) + 1 :]
        use = (name == "droid" and env == "droid") or (
            name == "sim"
            and env in BEST
            and (kind in ("lewm", BEST[env]) or (env == "fourroom" and kind == "hwm_l3"))
        )
        if use:
            files.append(path)
    return files


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["sim", "droid"])
    p.add_argument("--jobs", type=int, default=3)
    x = p.parse_args()
    with ThreadPoolExecutor(x.jobs) as ex:
        files = list(ex.map(fetch, group(x.name)))
    print("checked", len(files), "files", flush=True)
