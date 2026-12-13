"""List, fetch and verify the public Fiber-JEPA research archives. No login required."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "benchmarks" / "artifacts"
BASE = "https://github.com/tomdif/FiberJepa/releases/download"
VALID_TOP = {"models", "results"}
HASH = re.compile(r"[a-f0-9]{64}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path: Path, receipt: dict) -> None:
    require(path.is_file() and not path.is_symlink(), f"Not a regular file: {path}")
    require(path.stat().st_size == receipt["bytes"], f"Size mismatch for {path}")
    require(checksum(path) == receipt["sha256"], f"SHA-256 mismatch for {path}")


def check_manifest(name: str, record: dict) -> None:
    require(re.fullmatch(r"[a-z0-9-]+", name), "Unexpected bundle name")
    require(record["asset"] == f"{name}.zip", "Unexpected asset name")
    require(
        re.fullmatch(r"[a-z0-9.-]+", record["tag"]) and record["tag"] not in {".", ".."},
        "Invalid tag",
    )
    require(HASH.fullmatch(record["sha256"]) and record["bytes"] > 0, "Archive identity")
    require(record["files"], "Empty archive")
    size = 0
    for key, item in record["files"].items():
        parts = PurePosixPath(key).parts
        play = re.fullmatch(
            r"data/contour/(?:fixed|varied|continuous|saturated)/(?:play\.json|group[01][0-9]{2}\.npz)",
            key,
        )
        practice = re.fullmatch(
            r"data/tempo/(?:practice|round[123]|edge|sprint|stretch)/"
            r"(?:settings\.json|practice\.json|group(?:[0-2]\d\d|3[01]\d)\.npz)",
            key,
        )
        sample = re.fullmatch(
            r"data/tempo/(?:latency/stream(?:00|12|22)\.npz|"
            r"tournament/(?:settings\.json|practice\.json|set(?:0\d{3}|10[01]\d|102[0-3])\.npz))",
            key,
        )
        slip = re.fullmatch(
            r"data/(?:slip|sector)/(?:index\.json|settings\.json|"
            r"set(?:0[01]\d{2}|02[0-4]\d|025[0-5]|09[6-9]\d|10[01]\d|102[0-3])\.npz)",
            key,
        )
        require(
            (len(parts) >= 2 and parts[0] in VALID_TOP)
            or play is not None
            or practice is not None
            or sample is not None
            or slip is not None,
            f"Invalid destination: {key}",
        )
        require(
            all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", part) for part in parts)
            and "/".join(parts) == key,
            f"Bad path: {key}",
        )
        require(HASH.fullmatch(item["sha256"]) and item["bytes"] >= 0, f"Invalid digest: {key}")
        size += item["bytes"]
    require(record["expanded_bytes"] == size, "Incorrect expanded size")


def catalog(folder: Path = CATALOG) -> dict:
    bundles = {}
    known = set()
    for path in sorted(folder.glob("*.json")):
        item = json.loads(path.read_text())
        check_manifest(path.stem, item)
        keys = {k.casefold() for k in item["files"]}
        require(
            len(keys) == len(item["files"]) and known.isdisjoint(keys), "Duplicate package path"
        )
        known.update(keys)
        bundles[path.stem] = item
    return bundles


def destination(root: Path, rel: str) -> Path:
    path = root
    for part in PurePosixPath(rel).parts:
        path = path / part
        require(not path.is_symlink(), f"Will not write through symlink: {path}")
    require(root.resolve() in path.resolve().parents, f"Outside target: {path}")
    return path


def install(archive: Path, record: dict, root: Path) -> None:
    """Validate every member before linking new files. Never replace a user's file."""
    check_manifest(Path(record["asset"]).stem, record)
    verify(archive, record)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fiber-", dir=root) as stage, ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "Duplicate archive entry")
        payload = {n for n in names if not n.startswith("terms/") and n != "SHA256SUMS"}
        require(payload == set(record["files"]), "Archive members do not match manifest")
        pending = []
        for n, (key, meta) in enumerate(record["files"].items()):
            path = destination(root, key)
            require(z.getinfo(key).file_size == meta["bytes"], f"Wrong archive member size: {key}")
            if path.exists():
                verify(path, meta)
                continue
            tmp = Path(stage) / str(n)
            with z.open(key) as src, tmp.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            verify(tmp, meta)
            pending.append((tmp, key))
        for tmp, key in pending:
            target = destination(root, key)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(tmp, target)


def check_installed(root: Path, record: dict) -> None:
    for rel, item in record["files"].items():
        verify(destination(root, rel), item)


def fetch(record: dict, root: Path, local: Path | None = None) -> None:
    missing = False
    for rel, item in record["files"].items():
        path = destination(root, rel)
        if path.exists():
            verify(path, item)
        else:
            missing = True
    if not missing:
        return
    if local:
        install(local / record["asset"], record, root)
        return
    url = f"{BASE}/{record['tag']}/{record['asset']}"
    print(f"Downloading {url}", flush=True)
    with tempfile.TemporaryDirectory(prefix="fiber-download-") as d:
        path = Path(d) / record["asset"]
        with urllib.request.urlopen(url, timeout=180) as src, path.open("xb") as dst:
            while chunk := src.read(1 << 20):
                require(dst.tell() + len(chunk) <= record["bytes"], "Download larger than expected")
                dst.write(chunk)
        install(path, record, root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["list", "fetch", "verify"], nargs="?", default="list")
    p.add_argument("bundles", nargs="*", help="Names from the catalog")
    p.add_argument(
        "--all", action="store_true", help="All listed archives, including exploratory trials"
    )
    p.add_argument(
        "--root", type=Path, default=ROOT, help="Destination for models, results and synthetic play"
    )
    p.add_argument(
        "--from-dir", type=Path, help="Use predownloaded ZIPs without accessing the network"
    )
    args = p.parse_args()
    bundles = catalog()
    names = (
        list(bundles) if args.all or (args.command == "list" and not args.bundles) else args.bundles
    )
    if not names or any(k not in bundles for k in names):
        p.error(
            "Choose at least one valid bundle name or use --all. Run list to see available names."
        )
    for name in names:
        entry = bundles[name]
        if args.command == "list":
            print(f"{name:<22} {entry['bytes'] / 1e6:7.1f} MB  {entry['title']}")
            continue
        if args.command == "fetch":
            fetch(entry, args.root, args.from_dir)
        check_installed(args.root, entry)
        print(f"Verified {name} ({len(entry['files'])} files)", flush=True)


if __name__ == "__main__":
    main()
