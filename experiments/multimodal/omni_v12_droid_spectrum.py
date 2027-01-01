"""Translation as a phase shift for DROID.

Constrain 18 of the existing representation coordinates to rotate under XYZ
translation. There is no camera-specific offset target. Translation from one
frame to another predicts the later phases. A fixed viewpoint-dependent phase
cancels out. Use an identical inverse loss, augmentations and architecture across
conditions. No weights or data from the Reacher experiments enter the model.
"""

import math
from pathlib import Path
from unittest.mock import patch

import torch

from . import omni_v12_droid_arc as arc
from .omni_v12_droid_grasp_cache import split_sites
from .omni_v12_droid_motion_pair import transplant
from .omni_v12_droid_path_cache import OUT, SHARDS, digest, load, save
from .omni_v12_droid_stationary import Anchored
from .omni_v12_droid_triangle import reframe

RESULT = OUT / "spectrum"
MODES = ["spectrum", "misaligned", "coarse"]


def rotate(a, theta):
    x, y = a.unbind(-1)
    s, c = theta.sin(), theta.cos()
    return torch.stack([x * c - y * s, x * s + y * c], -1)


def transport(z, xyz, mode):
    assert mode in MODES
    # Last axis identifies real and imaginary parts. Three frequency
    # bands let coarse motion remain identifiable over the workspace.
    raw = z.float()[:, :, :18].reshape(len(z), 2, 3, 3, 2)
    norm = raw.norm(dim=-1, keepdim=True)
    a, b = (raw / norm.clamp_min(0.05)).unbind(1)
    omega = xyz.new_tensor([1.0, 2.0, 4.0] if mode != "coarse" else [1.0, 1.0, 1.0]) * math.pi
    if mode == "misaligned":
        xyz = xyz.roll(5, 0)
    theta = xyz.float()[:, :, None] * omega
    predicted = rotate(a, theta)
    return ((predicted - b).square().sum(-1) + 0.01).sqrt().mean() + 0.04 * (norm - 1).square().mean()


class Spectrum(Anchored):
    def objective(self, pixels, targets, jepa):
        with torch.autocast("cuda", enabled=False):
            pixels = transplant(reframe(pixels))
        z = self.embed(pixels)
        c, p = self.estimate(z)
        gt = targets / self.scale

        def distance(x, y):
            xyz = torch.linalg.vector_norm(x[..., :3] - y[..., :3], dim=-1)
            return xyz.mean() + 0.23 * (x[..., 3:] - y[..., 3:]).abs().mean()

        inv = distance(c, gt[:, -1]) + 0.7 * distance(p[:, -1], gt[:, -1]) + distance(p, gt)
        with torch.autocast("cuda", enabled=False):
            return inv + 0.65 * transport(z, targets[:, -1, :3], jepa)


def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    rows = arc.dataset_index(SHARDS)
    sites, _ = split_sites()
    assert not {sites[sid] for _, r, sid, _, _ in rows if r == "train"} & {1, 4, 7, 8, 10}
    valid = arc.validation(rows)
    spec = dict(
        steps=8500,
        batch=128,
        seeds=arc.SEEDS,
        modes=MODES,
        source=digest(Path(__file__)),
        trainer=digest(Path(arc.__file__)),
        deps={
            n: digest(Path(__file__).with_name(f"omni_v12_droid_{n}.py"))
            for n in ["path_cache", "triangle", "motion_pair", "grasp_cache", "stationary"]
        },
        indexes={str(nr): digest(OUT / f"cache_{nr:02}.json") for nr in SHARDS},
        dev=valid[2],
        labels="measured Cartesian motion and grip, no calibration",
        primary="Spectrum versus existing pin on unseen sites. Compare misaligned displacements and low frequencies alone with identical architecture, samples and inverse loss. Mean discrete Frechet distance on all selected windows, then 80 mm moving skill. Same five labs as response using two endpoint images only.",
    )
    lock = RESULT / "plan.json"
    if lock.exists():
        assert load(lock) == spec
    else:
        save(lock, spec)
    data = arc.Data(rows)
    for s in arc.SEEDS:
        for mode in MODES:
            root = RESULT / mode
            root.mkdir(exist_ok=True)
            dest = root / f"s{s}_8500.json"
            if dest.exists():
                assert digest(dest.with_suffix(".pt")) == load(dest)["weights"]
                continue
            print(mode, s, flush=True)
            with patch.object(arc, "Arc", Spectrum):
                arc.train(data, valid, dict(spec, jepa=mode), root, s)


if __name__ == "__main__":
    run()
