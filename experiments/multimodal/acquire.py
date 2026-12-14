"""Fetch complete, checksummed robot archives without relying on a sparse image index."""

import argparse
import tarfile
from pathlib import Path

from .download import fetch
from .robot_data import DOMAINS, ensure

# Filenames inside tar archives differ from the names used by the local reader.
SIZES = {"tworoom": 12775849984, "pusht": 46300921856, "reacher": 98905882624, "cube": 101942558720}
NAMES = {"tworoom": "tworoom.h5", "reacher": "reacher.h5", "cube": "cube_single_expert.h5"}


def copy_h5(reader, path, size):
    """Write a single HDF5 payload, bounding decompression and avoiding extraction of paths."""
    temp = path.with_suffix(".partial")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temp.open("xb") as out:
        remaining = size
        while remaining:
            chunk = reader.read(min(8 << 20, remaining))
            ensure(chunk, "Short HDF5 payload")
            if remaining == size:
                ensure(chunk.startswith(b"\x89HDF\r\n\x1a\n"), "Bad HDF5 signature")
            out.write(chunk)
            remaining -= len(chunk)
        ensure(not reader.read(1), "Excess HDF5 payload")
    temp.rename(path)


def acquire(name, root, data):
    import zstandard as zstd

    from fiber.data import FILE_NAMES
    from scripts.download import RELEASE

    repo, filename, length, sha, _ = RELEASE[name]
    path = data / FILE_NAMES[name]
    if path.exists():
        raise FileExistsError(f"Already present at {path}. Use robot_data to pack it.")
    archive = root / "robot" / filename
    url = f"https://huggingface.co/datasets/quentinll/lewm-{repo}/resolve/main/{filename}"
    fetch((url, archive, length, sha), False)
    with (
        archive.open("rb") as f,
        zstd.ZstdDecompressor().stream_reader(f, read_across_frames=True) as z,
    ):
        if name == "pusht":
            copy_h5(z, path, SIZES[name])
        else:
            with tarfile.open(fileobj=z, mode="r|") as src:
                m = src.next()
                ensure(
                    m is not None
                    and m.isfile()
                    and m.name == NAMES[name]
                    and m.size == SIZES[name],
                    "Unexpected archive layout",
                )
                copy_h5(src.extractfile(m), path, SIZES[name])
    print(name, path, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=DOMAINS, default=DOMAINS)
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--data", type=Path, default=Path("data"))
    a = p.parse_args()
    for task in a.tasks:
        acquire(task, a.root, a.data)
