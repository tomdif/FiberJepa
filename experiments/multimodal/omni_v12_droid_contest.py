"""Hold the initial view fixed for every action negative.

A contrastive loss across unrelated scenes may be solved by recognizing
backgrounds. Re-use one current embedding for all candidate actions and
score each proposed visual change against the very same target. Training
uses recorded poses as the definition of motion, with no camera calibration.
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

RESULT = OUT / "same_start"
MODES = ["inverse", "ordinary", "contest", "permuted"]


def score_changes(model, z, move):
    # Row zero denotes the true path. The remaining candidates have a
    # different physical displacement but exactly the same first image.
    left, right = z.float().unbind(1)
    n = len(z)
    offsets = torch.arange(12, device=z.device) * 11
    ix = (torch.arange(n, device=z.device)[:, None] + offsets) % n
    candidates = move[ix].flatten(2)
    repeated = left[:, None].expand(-1, len(offsets), -1)
    dz = model.forward_effect(torch.cat([repeated, candidates], 2)).float()
    similarity = F.cosine_similarity(dz, (right - left).detach()[:, None], dim=-1)
    logits = similarity / 0.088
    return F.cross_entropy(logits, torch.zeros(n, device=z.device, dtype=torch.long)), dz[:, 0]


class Contest(arc.Arc):
    def objective(self, pixels, targets, jepa):
        with torch.autocast("cuda", enabled=False):
            x = transplant(reframe(pixels))
        if jepa in ["inverse", "ordinary"]:
            return super().objective(x, targets, jepa == "ordinary")
        z = self.embed(x)
        c, p = self.estimate(z)
        gt = targets / self.scale

        def distance(x, y):
            xyz = torch.linalg.vector_norm(x[..., :3] - y[..., :3], dim=-1)
            return xyz.mean() + 0.23 * (x[..., 3:] - y[..., 3:]).abs().mean()

        inv = distance(c, gt[:, -1]) + 0.7 * distance(p[:, -1], gt[:, -1]) + distance(p, gt)
        q = gt if jepa == "contest" else gt.roll(5, 0)
        cost, dz = score_changes(self, z, q)
        a, b = z.unbind(1)
        return inv + 0.15 * cost + 0.25 * (1 - F.cosine_similarity(a + dz, b.detach())).mean()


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
        primary="Contest vs inverse-only on unselected DROID reserve windows. Same data and augmentation. Other panels used for development. Compare stages separately.",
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
            with patch.object(arc, "Arc", Contest):
                arc.train(data, valid, dict(spec, jepa=mode), root, s)


if __name__ == "__main__":
    run()
