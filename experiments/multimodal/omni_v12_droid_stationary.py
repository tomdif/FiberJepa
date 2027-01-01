"""DROID motion paths with an exact zero-motion constraint.

Use two counterfactual predictions as a control variate. A camera pair
compared with itself supplies a per-scene offset for path curvature. An
action-conditioned embedding compared with zero commands supplies the
reference for its predicted change. RGB pairs and observed motions only.
"""

from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import omni_v12_droid_arc as arc
from .omni_v12_droid_grasp_cache import split_sites
from .omni_v12_droid_motion_pair import transplant
from .omni_v12_droid_path_cache import OUT, SHARDS, digest, load, save
from .omni_v12_droid_triangle import reframe

RESULT = OUT / "stationary"
MODES = ["pin", "flow", "scramble"]


def pin(net, a, b):
    # Reference curvature for a stationary pair, averaged over both poses.
    x = torch.stack([a, a, b], dim=1)
    y = torch.stack([b, a, b], dim=1)
    q = net(torch.cat([x, y, y - x], dim=2).flatten(0, 1)).view(-1, 3, arc.BIN, 7)
    return q[:, 0] - 0.5 * (q[:, 1] + q[:, 2])


def change(fn, a, u):
    cmd = u.flatten(1)
    start = a.repeat(2, 1)
    move = torch.cat([cmd, torch.zeros_like(cmd)])
    obs, still = fn(torch.cat([start, move], dim=1)).float().chunk(2)
    return obs - still


class Anchored(arc.Arc):
    def estimate(self, z):
        a, b = z.unbind(1)
        c = self.potential(b) - self.potential(a)
        return c, self.t * c[:, None] + pin(self.arc, a, b)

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
        if jepa == "pin":
            return inv
        assert jepa in ["flow", "scramble"]
        a, b = z.unbind(1)
        u = gt if jepa == "flow" else gt.roll(5, 0)
        rev = torch.cat([torch.zeros_like(u[:, :1]), u[:, :-1]], 1).flip(1) - u[:, -1:]
        x, y = torch.cat([a, b], 0), torch.cat([b, a], 0)
        dz = change(self.forward_effect, x, torch.cat([u, rev], 0))
        with torch.autocast("cuda", enabled=False):
            now = x.float()
            goal = y.float().detach()
            logits = F.normalize(dz) @ F.normalize(goal - now.detach()).T / 0.11
            nce = F.cross_entropy(logits, torch.arange(len(x), device=dz.device))
            return inv + 0.15 * nce + 0.25 * (1 - F.cosine_similarity(now + dz, goal)).mean()


def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    rows = arc.dataset_index(SHARDS)
    sites, _ = split_sites()
    assert not {sites[sid] for _, r, sid, _, _ in rows if r == "train"} & {1, 7, 8}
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
            for n in ["path_cache", "triangle", "motion_pair", "grasp_cache"]
        },
        indexes={str(nr): digest(OUT / f"cache_{nr:02}.json") for nr in SHARDS},
        dev=valid[2],
        labels="measured Cartesian motion and grip, no calibration",
        primary="Flow against pin on unseen sites. Also test pin vs inverse, flow vs ordinary, and a shuffled control. Primary outcome is mean absolute discrete Frechet distance on all hash-selected windows. Site groups averaged equally. Secondary score on 80 mm movements.",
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
            with patch.object(arc, "Arc", Anchored):
                arc.train(data, valid, dict(spec, jepa=mode), root, s)


if __name__ == "__main__":
    run()
