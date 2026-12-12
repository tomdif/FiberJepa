"""Download verified DROID copies from the H-JEPA release. Never run archive code."""

import argparse
import hashlib
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SHA = "cc05cb8d2aaf9aec0d5364d073c6369ff760b60b"
URL = "https://huggingface.co/datasets/jepa-world-models/h-jepa/resolve/" + SHA + "/droid/"
ROOT = Path("data/hjepa/droid")
FILES = {
    "SHA256SUMS": "b4713017bd8acc9cd66857b259a2c7176c45143513c24612c460cff642c6f375",
    "droid_paths_minus16_256p.csv": "d6ea11a10d2401e145cce1105508687d381baec54064ebf59a2bd92d0ef2ba5c",
    "droid_val_indist_256p.csv": "bcd3ba9d084b0553cba648d708dd18ed5ab8597b1b915afc6b8363f82e1fb9a8",
}


def fetch(name, digest):
    path = ROOT / name
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    if not path.exists():
        cmd = [
            "curl",
            "-fsSL",
            "--retry",
            "12",
            "--retry-all-errors",
            "--connect-timeout",
            "15",
            "--speed-time",
            "90",
            "--speed-limit",
            "5000",
            "-C",
            "-",
            "-o",
            str(tmp),
            URL + name,
        ]
        subprocess.run(cmd, check=True)
    with open(path if path.exists() else tmp, "rb") as f:
        value = hashlib.file_digest(f, "sha256").hexdigest()
    if value != digest:
        raise IOError(f"checksum mismatch for {name}")
    if not path.exists():
        tmp.replace(path)
    return path


def unpack(entry):
    name, digest = entry
    marker = ROOT / (name + ".complete")
    if marker.exists() and marker.read_text().strip() == digest:
        return
    t = time.monotonic()
    path = fetch(name, digest)
    with tarfile.open(path, "r:") as tar:
        for member in tar:
            if not (member.isdir() or member.isfile()):
                raise IOError(f"unexpected archive member: {member.name}")
            parts = Path(member.name).parts
            if not parts or parts[0] not in ("droid_256p", "droid_raw") or ".." in parts:
                raise IOError(f"unexpected path: {member.name}")
            tar.extract(member, ROOT, filter="data")
    marker.write_text(digest + "\n")
    if args.drop_archives:
        path.unlink()  # sole copy on this pod just fetched and unpacked above
    print(name, "verified and unpacked in", round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--drop-archives", action="store_true")
    p.add_argument("--max-shards", type=int, default=61)
    args = p.parse_args()
    for name, digest in FILES.items():
        fetch(name, digest)
    entries = [
        tuple(reversed(line.split())) for line in (ROOT / "SHA256SUMS").read_text().splitlines()
    ]
    assert len(entries) == 62 and entries[-1][0] == "droid_raw_eval16.tar"
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        list(ex.map(unpack, [entries[-1]] + entries[: args.max_shards]))
