"""Download and verify the public SoundAct stereo robot recordings."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .download import fetch

MANIFEST = Path("benchmarks/multimodal/soundact.json")


def files(root):
    spec = json.loads(MANIFEST.read_text())
    if (
        spec["repository"] != "joonsu0109/soundact_data"
        or spec["revision"] != "37d5e438b3f85518d7a54a4aefe5a7bbb81f39b2"
    ):
        raise ValueError("Wrong SoundAct revision")
    for i, (name, (size, sha)) in enumerate(spec["files"].items(), 1):
        if (
            not name.startswith(f"T{i}_")
            or ".." in Path(name).parts
            or not name.endswith(".zarr.zip")
        ):
            raise ValueError("Invalid file path")
        yield (
            f"https://huggingface.co/datasets/{spec['repository']}/resolve/{spec['revision']}/{name}",
            root / "soundact" / name,
            size,
            sha,
        )


def run(root, check):
    def get(f):
        fetch(f, check)
        print(f[1].parent.name, f[2], "bytes verified", flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(get, files(root)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("sources"))
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
