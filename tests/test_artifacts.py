"""Exercise the research archives without network access."""

from pathlib import Path
from zipfile import ZipFile

import pytest

from tools.artifacts import catalog, check_installed, check_manifest, checksum, fetch, install


def example(tmp_path: Path):
    original = tmp_path / "original"
    original.write_bytes(b"initial")
    spec = dict(bytes=7, sha256=checksum(original))
    files = {"models/one.pt": spec, "results/group/two.json": dict(spec)}
    archive = tmp_path / "demo.zip"
    with ZipFile(archive, "w") as f:
        for key in files:
            f.write(original, key)
    entry = dict(
        files=files,
        bytes=archive.stat().st_size,
        sha256=checksum(archive),
        tag="v1",
        asset=archive.name,
        expanded_bytes=14,
    )
    return archive, entry, tmp_path / "example"


def test_manifests():
    entries = catalog()
    assert {"standard-models", "long-models", "multi-models", "pro-controls"} <= set(entries)
    assert all(k.startswith("models/") for k in entries["standard-models"]["files"])


def test_independent_download_and_repeat(tmp_path):
    archive, entry, root = example(tmp_path)
    fetch(entry, root, tmp_path)
    check_installed(root, entry)
    archive.unlink()
    fetch(entry, root, tmp_path)
    assert (root / "models/one.pt").read_bytes() == b"initial"


def test_mismatch_never_clobbers_a_user_file(tmp_path):
    archive, entry, root = example(tmp_path)
    existing = root / "results/group/two.json"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"replace")
    with pytest.raises(ValueError, match="SHA-256"):
        install(archive, entry, root)
    assert existing.read_bytes() == b"replace"
    assert not (root / "models/one.pt").exists()


def test_failed_member_does_not_publish_earlier_members(tmp_path):
    archive, entry, root = example(tmp_path)
    entry["files"]["results/group/two.json"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        install(archive, entry, root)
    assert not (root / "models/one.pt").exists()


@pytest.mark.parametrize(
    "bad",
    [
        "/invalid",
        "data/one.pt",
        "data/sector/set0256.npz",
        "data/sector/set1024.npz",
        "data/sector/set0000.pkl",
        "data/sector/../index.json",
        "data/slip/set0256.npz",
        "data/slip/set0959.npz",
        "data/slip/set1024.npz",
        "data/slip/set0000.pkl",
        "data/slip/../index.json",
        "data/slip/practice.json",
        "data/contour/fixed/../play.json",
        "data/contour/fixed/group201.npz",
        "data/contour/varied/play.py",
        "data/tempo/edge/group320.npz",
        "data/tempo/edge/group000.pkl",
        "data/tempo/other/group014.npz",
        "data/tempo/latency/stream11.npz",
        "data/tempo/latency/stream12.py",
        "data/tempo/tournament/../practice.json",
        "data/tempo/tournament/set1024.npz",
        "data/tempo/tournament/set0000.pkl",
        "data/tempo/practice/../../settings.json",
        "models/../x",
        "models/./x",
        "models/.git/config",
        r"results/..\evil",
        "results//x",
    ],
)
def test_reject_unexpected_paths(tmp_path, bad):
    _, entry, _ = example(tmp_path)
    entry["files"][bad] = entry["files"].pop("models/one.pt")
    with pytest.raises(ValueError):
        check_manifest("demo", entry)


def test_reject_symlinked_parent(tmp_path):
    archive, entry, root = example(tmp_path)
    root.mkdir()
    (root / "models").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        install(archive, entry, root)
    assert not (tmp_path / "one.pt").exists()
