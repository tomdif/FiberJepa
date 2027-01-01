"""Learn components of visual motion which agree across uncalibrated views.

Both views see a single measured action history. An action-conditioned
prediction from one image should anticipate the corresponding change in
another camera's motion subspace. Only one camera is needed at evaluation.
No calibration labels are used. Robot motion is supervised.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_droid_arc as arc
from .omni_v12_droid_grasp_cache import split_sites
from .omni_v12_droid_motion_pair import transplant
from .omni_v12_droid_path_cache import OUT, SHARDS, digest, load, save
from .omni_v12_droid_stationary import Anchored, change
from .omni_v12_droid_triangle import reframe

RESULT = OUT / "consensus"
MODES = ["paired", "self", "wrong"]
N = 48


class Sync(arc.Data):
    def __init__(self, rows):
        super().__init__(rows)
        train = [r for r in rows if r[1] == "train"]
        lookup = {(r[2], r[3]): i for i, r in enumerate(train)}
        pairs = []
        for j, r in enumerate(train):
            if r[3] != 0 or (r[2], 1) not in lookup:
                continue
            k = lookup[(r[2], 1)]
            a, b = self.span[j]
            c, d = self.span[k]
            valid = min(b, d)
            assert valid > 0 and np.array_equal(
                self.delta[a : a + valid + arc.T], self.delta[c : c + valid + arc.T]
            )
            pairs.append((a, c, valid))
        self.both = np.array(pairs)
        print("synchronized recordings", len(pairs), flush=True)

    def batch(self, n, rng):
        assert n == 128
        a, b, w = self.both[rng.integers(len(self.both), size=N)].T
        shift = rng.integers(w)
        start, span = self.span[rng.integers(len(self.span), size=n - 2 * N)].T
        t = np.r_[a + shift, b + shift, start + rng.integers(span)]
        frames = self.rgb[np.stack([t, t + arc.T], 1)]
        actions = (
            self.delta[t[:, None] + np.arange(arc.T // arc.BIN, arc.T + 1, arc.T // arc.BIN)]
            - self.delta[t, None]
        )
        assert np.array_equal(actions[:N], actions[N : 2 * N])
        return torch.from_numpy(frames).cuda(non_blocking=True), torch.from_numpy(actions).cuda(
            non_blocking=True
        )


class Consensus(Anchored):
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
        assert jepa in MODES
        a, b = z.unbind(1)
        u = gt
        rev = torch.cat([torch.zeros_like(u[:, :1]), u[:, :-1]], 1).flip(1) - u[:, -1:]
        x, y = torch.cat([a, b], 0), torch.cat([b, a], 0)
        dz = change(self.forward_effect, x, torch.cat([u, rev], 0))
        with torch.autocast("cuda", enabled=False):
            now = x.float()
            goal = y.float().detach()
            true = goal - now.detach()
            # Compare against distinct action histories on each camera.
            # Opposite views of the same event never count as negatives.
            idx = torch.arange(len(z), device=z.device)

            def action_loss(which):
                ix = torch.cat([which, which + len(z)])
                scores = F.normalize(dz[ix]) @ F.normalize(true[ix]).T / 0.11
                return F.cross_entropy(scores, torch.arange(len(ix), device=z.device))

            nce = 0.5 * (action_loss(idx[N:]) + action_loss(torch.cat([idx[:N], idx[2 * N :]])))
            base = inv + 0.15 * nce + 0.25 * (1 - F.cosine_similarity(now + dz, goal)).mean()
            # The target is detached. Both cameras take turns predicting.
            # Only 64 of 256 features are constrained across views.
            card = idx[: 2 * N]
            other = card.roll(N)
            if jepa == "wrong":
                other = other.view(2, N).roll(7, 1).flatten()
            if jepa == "self":
                other = card
            val = torch.cat([card, card + len(z)])
            ref = torch.cat([other, other + len(z)])
            scores = F.normalize(dz[val, :64]) @ F.normalize(true[ref, :64]).T / 0.13
            target = torch.arange(4 * N, device=z.device)
            # Remove the other valid copy of the positive from the denominator.
            alt = target.view(2, 2, N).flip(1).flatten()
            scores = scores.scatter(1, alt[:, None], -1.0e4)
            return base + 0.09 * F.cross_entropy(scores, target)


def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    rows = arc.dataset_index(SHARDS)
    sites, _ = split_sites()
    assert not {sites[sid] for _, r, sid, _, _ in rows if r == "train"} & {1, 7, 8}
    valid = arc.validation(rows)
    spec = dict(
        steps=6500,
        batch=128,
        seeds=arc.SEEDS,
        modes=MODES,
        source=digest(Path(__file__)),
        trainer=digest(Path(arc.__file__)),
        deps={
            n: digest(Path(__file__).with_name(f"omni_v12_droid_{n}.py"))
            for n in ["stationary", "path_cache", "triangle", "motion_pair", "grasp_cache"]
        },
        indexes={str(nr): digest(OUT / f"cache_{nr:02}.json") for nr in SHARDS},
        dev=valid[2],
        labels="measured Cartesian motion and grip, no calibration",
        primary="Paired versus same camera prediction on synchronized training batches. Also shift the training partner. Validation is monocular. Six thousand five hundred updates, batch 128 including 48 aligned pairs and 32 single views. Site-balanced absolute Frechet error on previous windows at five excluded sites.",
    )
    lock = RESULT / "plan.json"
    if lock.exists():
        assert load(lock) == spec
    else:
        save(lock, spec)
    data = Sync(rows)
    for s in arc.SEEDS:
        for mode in MODES:
            root = RESULT / mode
            root.mkdir(exist_ok=True)
            dest = root / f"s{s}_6500.json"
            if dest.exists():
                assert digest(dest.with_suffix(".pt")) == load(dest)["weights"]
                continue
            print(mode, s, flush=True)
            with patch.object(arc, "Arc", Consensus):
                arc.train(data, valid, dict(spec, jepa=mode), root, s)


if __name__ == "__main__":
    run()
