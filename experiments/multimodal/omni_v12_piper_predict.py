"""Neural prediction in a shared PCA embedding of foreground occupancy.
All targets are learned from terminal RGB after replaying joint trajectories.
The second moment estimates uncertainty of the terminal image embedding.
"""

import argparse
from pathlib import Path

import numpy as np

from .omni_v12_piper_grid import digest, read, save
from .omni_v12_piper_outcomes import contrast
from .omni_v12_piper_replay import SCALE, Replay, candidates, describe

FITS = (3072, 3073, 3074)


def network(d):
    from torch import nn

    return nn.Sequential(
        nn.Linear(d, 160), nn.SiLU(), nn.Dropout(0.18), nn.Linear(160, 96), nn.SiLU(), nn.Linear(96, 41)
    )


def numpy_net(x, weights):
    for i in (0, 3, 5):
        x = x @ weights[f"{i}.weight"].T + weights[f"{i}.bias"]
        if i != 5:
            x = x / (1 + np.exp(np.clip(-x, -50, 50)))
    return x


def train(root):
    import torch

    torch.set_num_threads(1)
    folder = root / "outcome"
    raw = folder / "features.npz"
    receipt = read(folder / "receipt.json")
    assert digest(raw) == receipt["sha"] and len(receipt["checks"]) >= 1000
    spec = dict(
        features=receipt["sha"],
        source=digest(Path(__file__)),
        fits=list(FITS),
        steps=900,
        ensemble="mean of three fits",
    )
    lock = folder / "plan.json"
    if lock.exists():
        assert read(lock) == spec
    else:
        save(lock, spec)
    with np.load(raw) as data:
        x = torch.from_numpy(data["x"]).float()
        y = torch.from_numpy(data["z"] - data["goal"]).float()
        teacher = torch.from_numpy(data["teacher"])
    # Estimate E[Z'-goal] and E[||Z'-goal||^2]. The latter prevents a mean
    # over disparate failures from resembling a high-confidence plan.
    y = y / y.norm(dim=1).median().clamp_min(0.1)
    second = y.square().sum(1)
    scale = float(second.mean())
    for s in FITS:
        for arm in ["joint", "demo"]:
            torch.manual_seed(s)
            model = network(x.size(1))
            opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, spec["steps"], 0.00005)
            valid = torch.arange(len(teacher)) if arm == "joint" else torch.where(teacher)[0]
            for _ in range(spec["steps"]):
                idx = valid[torch.randint(len(valid), (128,))]
                p = model(x[idx])
                loss = (p[:, :-1] - y[idx]).square().sum(1).mean() + 0.6 * torch.nn.functional.smooth_l1_loss(
                    p[:, -1], second[idx] / scale
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                schedule.step()
            weights = {k: v.detach().numpy() for k, v in model.eval().state_dict().items()}
            np.testing.assert_allclose(
                numpy_net(x.numpy(), weights), model(x).detach().numpy(), rtol=1e-4, atol=3e-5
            )
            dest = folder / f"{arm}_{s}.npz"
            np.savez(dest, **weights)
            save(
                dest.with_suffix(".json"),
                dict(
                    sha=digest(dest),
                    fit=s,
                    n=len(valid),
                    arm=arm,
                    plan=digest(lock),
                    loss=float(loss.detach()),
                    scale=scale,
                    params=sum(p.numel() for p in model.parameters()),
                ),
            )
            print("fit", s, arm, len(valid), round(float(loss.detach()), 5))


class Predict(Replay):
    def __init__(self, root):
        super().__init__(root)
        folder = root / "outcome"
        cfg = read(folder / "plan.json")
        assert digest(Path(__file__)) == cfg["source"] and digest(folder / "features.npz") == cfg["features"]
        self.weights = {}
        self.proof = {"plan": digest(folder / "plan.json")}
        with np.load(folder / "features.npz") as d:
            assert self.ids == d["ids"].tolist()
            np.testing.assert_allclose(d["source_z"], self.z, atol=1e-5)
            self.code = d["commands"]
            self.offset = d["offset"]
            self.sigma = d["sigma"]
        for arm in ["joint", "demo"]:
            self.weights[arm] = []
            for s in FITS:
                f = folder / f"{arm}_{s}.npz"
                meta = read(f.with_suffix(".json"))
                assert meta["plan"] == self.proof["plan"] and meta["sha"] == digest(f)
                self.proof[f.stem] = digest(f)
                with np.load(f) as params:
                    self.weights[arm].append((dict(params), meta["scale"]))

    def rank(self, z, idx, arm):
        x = np.stack([contrast(z, self.z[i], self.code[i]) for i in idx])
        x = np.clip((x - self.offset) / self.sigma, -5, 5).astype(np.float32)
        costs = []
        for weights, scale in self.weights[arm]:
            p = numpy_net(x, weights)
            costs.append(0.45 * np.sum(p[:, :-1] ** 2, axis=1) / scale + 0.55 * p[:, -1])
        d = np.linalg.norm((self.z[idx] - z) / SCALE, axis=1)
        return np.mean(costs, axis=0) + 0.035 * d

    def act(self, img, mode):
        if mode in ["nearest", "phase", "shape"]:
            return super().act(img, mode)
        z = describe(img, self.bg)
        a, b, _, _ = candidates(z, self.z)
        ids = np.unique(np.r_[a[:9], b[:6]])
        scores = self.rank(z, ids, "demo" if mode == "demo" else "joint")
        best = ids[scores.argsort()]
        if mode == "combine":
            return self.phase(z, best[:4])
        return self.actions[best[0]]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    train(p.parse_args().root)
