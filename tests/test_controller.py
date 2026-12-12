"""Check the episode API on a tiny synthetic checkpoint, plus optional release files."""

import numpy as np
import pytest
import torch

from examples.pusht_pro import scene
from fiberjepa import PushTProController, SurfaceJEPA
from fiberjepa.inference import PRO_DIGESTS


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.pt"
    model = SurfaceJEPA(width=24, latent=8)
    model.initialize_kernel(np.stack([np.eye(2) * 12, np.eye(2) * 5, np.zeros((2, 2))]))
    torch.save(
        dict(model=model.state_dict(), config=model.cfg, step=1, steps=2, data="8d3a37dad7a5"), path
    )
    return path


def test_digest_checked_before_loading(tmp_path):
    path = tmp_path / "corrupted.pt"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        PushTProController(path)


def test_controller_validates_inputs_and_resets_history(checkpoint):
    controller = PushTProController(checkpoint, verify=False)
    image = scene((103, 105), (45, 88))
    with pytest.raises(RuntimeError, match="reset"):
        controller.act(image)
    with pytest.raises(ValueError, match="HWC"):
        controller.reset(image.transpose(2, 0, 1))
    with pytest.raises(TypeError, match="uint8"):
        controller.reset(image.astype(np.float32))
    controller.reset(image)
    np.testing.assert_array_equal(controller.act(image), np.zeros(2))
    controller.reset(scene((143, 87), (55, 77)))
    plan = controller.act(image)
    assert np.isfinite(plan).all() and np.abs(plan).max() <= 1
    controller.reset(torch.from_numpy(image))
    np.testing.assert_array_equal(controller.act(image), np.zeros(2))


@pytest.mark.checkpoints
@pytest.mark.parametrize("seed", PRO_DIGESTS)
def test_trained_controller(seed):
    from pathlib import Path

    checkpoint = Path(f"models/pro_{seed}.pt")
    if not checkpoint.exists():
        pytest.skip("download the checkpoints first")
    controller = PushTProController(checkpoint)
    controller.reset(scene((146, 94), (92, 60)))
    u = controller.act(scene((101, 100), (34, 111)))
    assert u.shape == (2,)
    assert np.abs(u).max() <= 1
    assert np.linalg.norm(u) > 1e-4
