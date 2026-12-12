"""Fetch frozen first-party model files from the private GitHub release.

Requires an authenticated GitHub CLI. Existing artifacts are checked in place
and are never replaced. Only the named files in the registry can be installed.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from .check_pro import ROOT, SEEDS, check, check_file, read
else:
    from check_pro import ROOT, SEEDS, check, check_file, read

TAG = "pusht-pro-v1"
REPOSITORY = "tomdif/FiberJepa"
TRACE_BUNDLE = "pusht-pro-traces.zip"


def download(name: str, output: Path) -> Path:
    if not shutil.which("gh"):
        raise RuntimeError(
            "Install GitHub CLI and use gh auth login to access the private release."
        )
    subprocess.run(
        [
            "gh",
            "release",
            "download",
            TAG,
            "--repo",
            REPOSITORY,
            "--pattern",
            name,
            "--dir",
            str(output),
        ],
        check=True,
    )
    return output / name


def install(src: Path, dest: Path, digest: str) -> None:
    check_file(src, digest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        check_file(dest, digest)
        return
    # Both paths live inside the same checkout. A link fails safely if another
    # process creates the destination between the existence check and install.
    dest.hardlink_to(src)


def traces(root: Path, archive: Path, stage: Path) -> None:
    records = root / "benchmarks/pusht-pro"
    metadata = read(records / "traces.json")
    check_file(archive, metadata["sha256"])
    with ZipFile(archive) as bundle:
        names = set()
        for split, labels in [
            ("test", [f"test{s}" for s in SEEDS]),
            ("dev", ["dev0", *[f"trim{s}" for s in SEEDS]]),
        ]:
            for label in labels:
                name = f"{split}/{label}_sensors.npz"
                names.add(name)
                digest = read(records / split / f"{label}_audit.json")["trace_sha"]
                tmp = stage / Path(name).name
                with bundle.open(name) as src, tmp.open("xb") as dest:
                    shutil.copyfileobj(src, dest)
                install(tmp, root / "results/pro" / name, digest)
                raw = records / split / f"{label}.jsonl"
                staged_result = stage / raw.name
                shutil.copyfile(raw, staged_result)
                result_hash = read(records / split / f"{label}_audit.json")["result_sha"]
                install(staged_result, root / "results/pro" / split / raw.name, result_hash)
        if set(bundle.namelist()) != names:
            raise ValueError("Unexpected members in the trace bundle.")


def fetch(with_traces: bool = False, root: Path = ROOT) -> None:
    check(root)
    records = root / "benchmarks/pusht-pro"
    lock = read(records / "lock.json")
    with tempfile.TemporaryDirectory(prefix=".pro-", dir=root) as tmp:
        stage = Path(tmp)
        for model in lock["models"]:
            dest = root / model["path"]
            if dest.exists():
                check_file(dest, model["sha"])
            else:
                install(download(dest.name, stage), dest, model["sha"])
            print("Verified", dest.name)
        if with_traces:
            traces(root, download(TRACE_BUNDLE, stage), stage)
    check(root, weights=True, traces=root / "results/pro" if with_traces else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-traces", action="store_true", help="also download development and test replays"
    )
    fetch(**vars(parser.parse_args()))
