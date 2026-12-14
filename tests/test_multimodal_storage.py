"""The disk-backed media path must preserve both views of every sampled window."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.multimodal import storage, storage_check, streams
from experiments.multimodal.download import digest
from experiments.multimodal.robot_data import store


def source(tmp_path):
    rng = np.random.default_rng(93)
    path = tmp_path / "soundact" / "train.npz"
    n = 26
    store(
        path,
        rgb=rng.integers(0, 256, (n, 3, 16, 16), dtype=np.uint8),
        wrist=rng.integers(0, 256, (n, 3, 16, 16), dtype=np.uint8),
        audio=rng.integers(0, 256, (n, 2, 16, 16), dtype=np.uint8),
        state=rng.normal(size=(n, 6)).astype(np.float32),
        action=rng.normal(size=(n, 3)).astype(np.float32),
        episode=np.arange(n) // 13,
        step=np.arange(n) % 13,
    )
    spec = {"train": {"windows": 6, "sha256": digest(path)}}
    (path.parent / "index.json").write_text(json.dumps(spec))
    return path


def test_mapped_samples_keep_original_times_and_targets(tmp_path):
    pack = source(tmp_path)
    cache = tmp_path / "cache"
    raw = storage.open_arrays(pack, digest(pack), cache)
    assert {k for k, v in raw.items() if isinstance(v, np.memmap)} == {"rgb", "wrist", "audio"}
    assert not list(cache.glob("*.partial"))
    same = dict(name="soundact", root=tmp_path, verify=False)
    resident = streams.load(**same)
    staged = streams.load(**same, cache=cache)
    assert resident.stats == staged.stats and resident.sha256 == staged.sha256
    rows = torch.tensor([2, 16, 17, 2])
    a, b = (ds.window(rows) for ds in (resident, staged))
    assert storage_check.signature(a) == storage_check.signature(b)
    assert torch.equal(b.history["audio"].present[0], torch.tensor([False, True]))
    assert torch.equal(b.future["rgb"], staged.data["rgb"][rows + 8])
    assert torch.equal(b.plan[:, 0], staged.data["action"][rows])
    assert torch.equal(b.history["action"].values[:, -1], staged.data["action"][rows - 1])
    for seed in (1, 70):
        assert storage_check.signature(storage_check.sample(resident, 32, seed)) == (
            storage_check.signature(storage_check.sample(staged, 32, seed))
        )


@pytest.mark.parametrize("short", [False, True])
def test_refuse_reused_damaged_cache(tmp_path, short):
    path = source(tmp_path)
    sha = digest(path)
    x = storage.member(path, "rgb", tmp_path, sha)
    block = Path(x.filename)
    del x
    buffer = block.read_bytes()
    block.write_bytes(buffer[:-1] if short else buffer[:-1] + bytes([buffer[-1] ^ 1]))
    with pytest.raises(ValueError, match="Media cache"):
        storage.member(path, "rgb", tmp_path, sha)
    with pytest.raises(ValueError, match="Cache identifier"):
        storage.member(path, "state", tmp_path, sha)
    with pytest.raises(ValueError, match="Cache identifier"):
        storage.member(path, "rgb", tmp_path, "../escape")


def test_cannot_replace_training_archive_under_cache(tmp_path):
    path = source(tmp_path)
    kwargs = dict(name="soundact", root=tmp_path, verify=False, cache=tmp_path / "cache")
    streams.load(**kwargs)
    with path.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="Data changed"):
        streams.load(**kwargs)
