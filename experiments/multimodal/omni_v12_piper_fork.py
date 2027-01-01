"""Project two candidate transport arcs into future RGB features.

Use a paired prediction head for each possible continuation of the same grasp.
A terminal embedding measures foreground inside the basket, at its edges and
elsewhere. These are handcrafted visual features for our MuJoCo setup. No
physical robot interfaces, environment state, contact labels or grades.
"""

import argparse
from pathlib import Path

import numpy as np

from .omni_v12_piper_clearance import carry
from .omni_v12_piper_consistent import silhouette
from .omni_v12_piper_phase import align, convex
from .omni_v12_piper_predict import FITS, network, numpy_net
from .omni_v12_piper_prospective import Wrist, pair
from .omni_v12_piper_replay import SCALE, candidates, describe
from .omni_v12_piper_rich import digest, read, save


def embedding(front, wrist, background):
    # All spatial parameters are in a fixed training camera at 160 x 120.
    h, w = np.indices((120, 160))
    delta = np.max(abs(front.astype(float) - background), axis=-1)
    fg = np.clip((delta - 14) / 24, 0, 1)
    t = fg[-1]
    inner = (abs(w - 85) < 13) & (abs(h - 91) < 17)
    support = (abs(w - 85) < 22) & (abs(h - 90) < 26)
    mass = t * inner
    area = mass.sum()
    rim = t * (support & ~inner)
    outside = t * (~support)
    wristdelta = np.mean(abs(wrist[1:4].astype(float) - wrist[0]), axis=(1, 2, 3))
    # Contrastive changes within the bin and collateral motion beyond it.
    inside = np.clip(area / 110, 0, 1)
    disturbed = np.clip((rim.sum() - 65) / 380, 0, 1)
    residual = np.clip(outside.sum() / max(70, 0.68 * fg[0].sum()), 0, 1)
    mx = (mass * (w - 85)).sum() / max(area, 1)
    my = (mass * (h - 91)).sum() / max(area, 1)
    feature = np.r_[
        inside,
        disturbed,
        residual,
        mx / 13,
        my / 17,
        np.clip(area / 350, 0, 2),
        np.sqrt((t * support).reshape(3, 40, 4, 40).mean((1, 3)).ravel()[4:]),
        wristdelta / 80,
        fg[1:4].sum((1, 2)) / 1900.0,
    ]
    assert feature.shape == (20,)
    return feature


def utility(z):
    # A visible change in the interior with little disturbance elsewhere.
    return z[..., 0] - 0.88 * z[..., 1] - 0.62 * z[..., 2]


def table(root):
    p = root / "fates"
    out = p / "model"
    out.mkdir(exist_ok=True)
    data = read(p / "plan.json")
    proof = digest(p / "plan.json")
    library = Wrist(root)
    assert data["variants"] == ["blend", "raise"]
    assert data["replay"] == digest(root / "wrists/plan.json")
    locate = {int(v): i for i, v in enumerate(library.ids)}
    assert set(k for k, v in data["rows"]) == set(locate) and len(data["rows"]) == 1785
    source = []
    donor = []
    y = []
    checks = {}
    steps = 0
    for k, v in data["rows"]:
        f = p / f"views/{k}.npz"
        info = read(f.with_suffix(".json"))
        assert info["plan"] == proof and info["seed"] == k and info["donor"] == v and info["sha"] == digest(f)
        assert k != v
        checks[k] = info["sha"]
        source.append(locate[k])
        donor.append(locate[v])
        steps += sum(info["steps"])
        with np.load(f) as d:
            a, b = d["front"], d["wrist"]
            assert a.shape == b.shape == (2, 5, 120, 160, 3)
            assert np.abs(a[0, 0].astype(float) - a[1, 0]).max() <= 2
            y.append(
                np.concatenate([embedding(xx, zz, library.bg[::4, ::4]) for xx, zz in zip(a, b, strict=True)])
            )
    scenes = np.c_[library.z, library.shape]
    x = pair(scenes[source], scenes[donor], library.action[donor], library.gap[donor], library.ref[donor])
    x = np.clip((x - library.offset) / library.sigma, -5, 5)
    y = np.stack(y)
    change = utility(y[:, 20:]) - utility(y[:, :20])
    a = out / "pairs.npz"
    np.savez_compressed(a, x=x.astype(np.float32), y=y.astype(np.float32), source=source, donor=donor)
    meta = dict(
        source=digest(Path(__file__)),
        lock=proof,
        wrist=library.proof,
        steps=steps,
        n=len(y),
        checks=checks,
        data=digest(a),
        fits=list(FITS),
        updates=1300,
        images="Front occupancy and wrist changes with paired readout",
    )
    save(out / "train.json", meta)
    print(
        "pairs",
        len(y),
        "steps",
        steps,
        "change",
        np.quantile(change, [0.05, 0.25, 0.5, 0.75, 0.95]),
        flush=True,
    )


def fit(root):
    import torch

    torch.set_num_threads(1)
    folder = root / "fates/model"
    lock = folder / "train.json"
    if not lock.exists():
        table(root)
    cfg = read(lock)
    assert cfg["source"] == digest(Path(__file__)) and cfg["data"] == digest(folder / "pairs.npz")
    with np.load(folder / "pairs.npz") as d:
        x = torch.tensor(d["x"])
        y = torch.tensor(d["y"])
    delta = utility(y[:, 20:]) - utility(y[:, :20])
    weight = torch.ones(40)
    weight[[0, 1, 2, 20, 21, 22]] = 3
    for s in FITS:
        perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(s + 614))
        for kind in ("paired", "shuffle"):
            f = folder / f"{kind}_{s}.npz"
            meta = f.with_suffix(".json")
            if meta.exists():
                assert read(meta)["sha"] == digest(f) and read(meta)["protocol"] == digest(lock)
                continue
            torch.manual_seed(s)
            net = network(x.size(1))
            opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.02)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["updates"], 0.00005)
            for _ in range(cfg["updates"]):
                i = torch.randint(len(x), (128,))
                j = i if kind == "paired" else perm[i]
                u = net(x[i])
                err = ((u[:, :40] - y[j]).square() * weight).mean()
                change = (u[:, 40] - delta[j]).square().mean()
                loss = err + 0.09 * change
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                scheduler.step()
            weights = {k: v.detach().numpy() for k, v in net.eval().state_dict().items()}
            np.testing.assert_allclose(
                numpy_net(x[:16].numpy(), weights), net(x[:16]).detach().numpy(), atol=0.00001
            )
            np.savez(f, **weights)
            save(
                meta,
                dict(
                    sha=digest(f),
                    protocol=digest(lock),
                    seed=s,
                    kind=kind,
                    params=sum(v.numel() for v in net.parameters()),
                    loss=float(loss.detach()),
                ),
            )
            print(s, kind, float(loss.detach()), flush=True)


class Fork(Wrist):
    def __init__(self, root):
        super().__init__(root)
        folder = root / "fates/model"
        lock = folder / "train.json"
        cfg = read(lock)
        assert (
            cfg["source"] == digest(Path(__file__))
            and cfg["wrist"] == self.proof
            and cfg["lock"] == digest(root / "fates/plan.json")
        )
        self.proof = dict(self.proof, paired_data=digest(lock))
        self.arc = {}
        for kind in ("paired", "shuffle"):
            self.arc[kind] = []
            for seed in FITS:
                f = folder / f"{kind}_{seed}.npz"
                assert read(f.with_suffix(".json"))["protocol"] == digest(lock)
                assert read(f.with_suffix(".json"))["sha"] == digest(f)
                self.proof[f.stem] = digest(f)
                with np.load(f) as d:
                    self.arc[kind].append(dict(d))

    def forecast(self, img):
        z = describe(img, self.bg)
        q = silhouette(img, self.bg)
        a, b, _, _ = candidates(z, self.z)
        use = np.unique(np.r_[a[:10], b[:6]])
        x = pair(
            np.r_[z, q], np.c_[self.z[use], self.shape[use]], self.action[use], self.gap[use], self.ref[use]
        )
        x = np.clip((x - self.offset) / self.sigma, -5, 5).astype(np.float32)
        ds = np.linalg.norm((self.z[use] - z) / SCALE, axis=1)
        scores = []
        for weights, scale in self.models["future"]:
            y = numpy_net(x, weights)
            scores.append(0.6 * y[:, -1] + 0.4 * np.sum(y[:, :-1] ** 2, axis=1) / scale)
        cost = np.mean(scores, axis=0) + 0.22 * ds
        result = {}
        for kind, models in self.arc.items():
            v = np.stack([numpy_net(x, m) for m in models])
            u = utility(v[:, :, :40].reshape(len(models), len(use), 2, 20))
            diff = 0.5 * ((u[:, :, 1] - u[:, :, 0]) + v[:, :, 40])
            result[kind] = (u.mean(0), diff.mean(0))
        return z, use, cost, result

    def choose(self, state, variant):
        z, use, cost, result = state
        u, diff = result["shuffle" if variant == "shuffle" else "paired"]
        if variant == "select":
            cost = cost - 0.52 * np.max(u, axis=1)
        order = cost.argsort()
        dist = np.linalg.norm(self.action[use] - self.action[use[order[0]]], axis=1)
        keep = order[dist[order] < 0.78][:5]
        coords = (self.z[use[keep], :2] - z[:2]) / 22
        w = convex(coords, np.zeros(2))
        ids = keep[w > 0.01]
        w = w[w > 0.01]
        w = w / w.sum()
        base = align([self.actions(i) for i in use[ids]], w, True)
        d = float(w @ diff[ids])
        raised = (variant == "raise") or (variant in ("select", "paired", "shuffle") and d > 0.06)
        outcome = carry(base, "raise" if raised else "blend")
        return outcome, dict(
            raise_arc=raised,
            diff=d,
            templates=self.ids[use[ids]].tolist(),
            weights=w.tolist(),
            forecast=(w @ u[ids]).tolist(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    fit(p.parse_args().root)
