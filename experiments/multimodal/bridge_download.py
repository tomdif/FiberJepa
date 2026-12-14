"""Download the checksum-pinned Berkeley BridgeData V2 conversion."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

from . import audit, download
from .robot_data import ensure

INDEX = audit.PAPER / "bridge_sources.json"
ROOT = Path("sources/bridge")
REVISION = "e52a7cfa7d9acdc6cf7a4ef630c403f78ed743e2"
REPOSITORY = "ember-lab-berkeley/bridge_v2"
VIEWS = ("primary", "wrist")


def records(root, parts):
    registry = audit.record(INDEX)
    ensure(
        registry["repository"] == REPOSITORY and registry["revision"] == REVISION,
        "Unknown data version",
    )
    for key, (size, sha) in registry["files"].items():
        path = PurePosixPath(key)
        ensure(
            not path.is_absolute() and ".." not in path.parts and key == str(path),
            "Unsafe filename",
        )
        group = path.parts[1].split(".")[-1] if path.parts[0] == "videos" else "meta"
        ensure(group in (*VIEWS, "meta") and size > 0 and len(sha) == 64, "Invalid input")
        if group in parts:
            yield (
                f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{key}",
                root / path,
                size,
                sha,
            )


def acquire(root, parts, workers, check):
    pending = list(records(root, parts))
    ensure(pending and 1 <= workers <= 12, "Empty request or invalid worker count")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(download.fetch, row, check): row[1] for row in pending}
        for i, task in enumerate(as_completed(jobs), 1):
            task.result()
            print(i, len(pending), jobs[task], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--parts", nargs="+", choices=("meta", *VIEWS), default=("meta", "primary"))
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    acquire(a.source, a.parts, a.workers, a.check)
