"""All eight public multi-cube downloads resolve in a clean checkout."""

import hashlib
import zipfile

import pytest

from scripts import get_multi as src


@pytest.mark.parametrize(
    "count,tag", [(2, "double"), (3, "triple"), (4, "quadruple"), (8, "octuple")]
)
@pytest.mark.parametrize("split", ["train", "val"])
def test_multi_source(tmp_path, monkeypatch, count, tag, split):
    stem = f"cube-{tag}-play-v0" + ("-000" if count == 8 else "")
    name = stem + ("-val" if split == "val" else "") + ".npz"
    url = src.BASE + ("cube-octuple-play-100m-v0/" if count == 8 else "") + name
    assert len(src.SHA[name]) == 64
    monkeypatch.setattr(src, "FOLDER", tmp_path)

    def fetch(args, check):
        assert check and args[-1] == url
        path = tmp_path / (name[:-4] + ".partial")
        assert args[-2] == str(path)
        with zipfile.ZipFile(path, "w") as f:
            for part in ("qpos", "qvel", "observations"):
                f.writestr(part + ".npy", b"")
        monkeypatch.setitem(src.SHA, name, hashlib.sha256(path.read_bytes()).hexdigest())

    monkeypatch.setattr(src.subprocess, "run", fetch)
    src.fetch(count, split)
    assert (tmp_path / name).exists()
    monkeypatch.setitem(src.SHA, name, "0" * 64)
    with pytest.raises(OSError, match="Checksum mismatch"):
        src.fetch(count, split)
