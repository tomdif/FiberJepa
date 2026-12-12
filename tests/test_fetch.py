"""The download helper must preserve pre-existing checkpoints and reject damaged files."""

import hashlib

import pytest

from tools.fetch_pro import install


def test_install_validates_before_creating_file(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "weights.pt"
    src.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        install(src, dst, "0" * 64)
    assert not dst.exists()


def test_install_keeps_existing_user_file(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "weights.pt"
    src.write_bytes(b"verified")
    dst.write_bytes(b"user")
    with pytest.raises(ValueError, match="SHA-256"):
        install(src, dst, hashlib.sha256(src.read_bytes()).hexdigest())
    assert dst.read_bytes() == b"user"


def test_install_can_be_repeated(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "weights.pt"
    src.write_bytes(b"verified")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    install(src, dst, digest)
    install(src, dst, digest)
    src.unlink()
    assert dst.read_bytes() == b"verified"
