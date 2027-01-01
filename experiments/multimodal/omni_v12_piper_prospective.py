"""Learn to predict a change of view from the moving wrist.

Train on alternate layouts, keeping the donor commands identical between
the actual pre-contact image and its reference. At decision time we see only
front RGB. Forecast a candidate's mismatch from its reference wrist embedding.
"""

import argparse
from pathlib import Path

import numpy as np

from .omni_v12_piper_consistent import silhouette
from .omni_v12_piper_phase import align, convex
from .omni_v12_piper_predict import FITS, network, numpy_net
from .omni_v12_piper_replay import SCALE, candidates, describe
from .omni_v12_piper_retail import digest, read, save


def feature(x):
    # Local color deviations reduce dependence on global brightness.
    v = x.reshape(12, 10, 16, 10, 3).mean((1, 3)) / 255.0
    y = v.mean(-1)
    y = (y - y.mean()) / max(0.10, y.std())
    return np.r_[
        y.ravel(), np.diff(y, axis=0).ravel(), np.diff(y, axis=1).ravel(), (v - v.mean((0, 1))).ravel() * 2
    ]


def pair(scene, reference, action, gap, code):
    delta = scene - reference
    return np.concatenate([delta, np.abs(delta), reference, action, gap[:, None], code], axis=1)


def build(root):
    p = root / "wrists"
    folder = p / "model"
    folder.mkdir(exist_ok=True)
    plan = read(p / "plan.json")
    assert plan["code"] == digest(p / "library.npz")
    lock = digest(p / "plan.json")
    with np.load(p / "library.npz") as z:
        a = np.c_[z["z"], z["shape"]]
        ids = z["ids"].tolist()
        refs = np.stack([feature(x) for x in z["views"]])
        action = z["q"]
        gap = z["gap"]
    viewed = []
    source = []
    donor = []
    checks = {}
    steps = 0
    for i, j in plan["rows"]:
        f = p / "views" / f"{i}_{j}.npz"
        r = read(f.with_suffix(".json"))
        assert r["plan"] == lock and r["ref"] == j and r["seed"] == i and r["archive"] == digest(f)
        steps += r["steps"]
        checks[f.stem] = r["archive"]
        if r["ended"]:
            continue
        assert r["target"] == r["steps"]
        with np.load(f) as z:
            viewed.append(feature(z["view"]))
        source.append(ids.index(i))
        donor.append(ids.index(j))
    donor = np.array(donor)
    source = np.array(source)
    both = np.concatenate([refs, np.stack(viewed)])
    both -= both.mean(0)
    # Retain the 40 leading directions in the union of wrist observations.
    val, vec = np.linalg.eigh(both.T @ both / len(both))
    scale = np.sqrt(val[-40:].sum())
    code = (both @ vec[:, -40:]) / scale
    ref = code[: len(refs)]
    y = code[len(refs) :] - ref[donor]
    x = pair(a[source], a[donor], action[donor], gap[donor], ref[donor])
    offset = x.mean(0)
    sigma = x.std(0).clip(0.001)
    x = np.clip((x - offset) / sigma, -5, 5)
    meta = dict(
        collector=digest(p / "collector_0.json"),
        inputs=lock,
        sha=digest(Path(__file__)),
        steps=steps,
        checks=checks,
        n=len(x),
        fits=list(FITS),
        updates=1400,
        targets="Counterfactual pre-grip wrist changes and squared norm. Shuffled labels are a negative control.",
    )
    out = folder / "train.npz"
    np.savez_compressed(
        out,
        ref=ref,
        offset=offset,
        sigma=sigma,
        x=x.astype(np.float32),
        y=y.astype(np.float32),
        source=source,
        donor=donor,
    )
    meta["table"] = digest(out)
    save(folder / "training.json", meta)
    print(
        "wrist examples", len(x), "steps", steps, "retained", float(val[-40:].sum() / val.sum()), flush=True
    )


def fit(root):
    import torch

    torch.set_num_threads(1)
    m = root / "wrists/model"
    lock = m / "training.json"
    if not lock.exists():
        build(root)
    spec = read(lock)
    assert spec["sha"] == digest(Path(__file__)) and spec["table"] == digest(m / "train.npz")
    with np.load(m / "train.npz") as d:
        x = torch.tensor(d["x"])
        y = torch.tensor(d["y"])
    energy = y.square().sum(1)
    scale = float(energy.mean())
    for seed in FITS:
        shuffle = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed + 3190))
        for kind in ("future", "permute"):
            dest = m / f"{kind}_{seed}.npz"
            note = dest.with_suffix(".json")
            if note.exists():
                assert read(note)["sha"] == digest(dest) and read(note)["protocol"] == digest(lock)
                continue
            torch.manual_seed(seed)
            net = network(x.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.02)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, spec["updates"], 0.00005)
            for _ in range(spec["updates"]):
                i = torch.randint(len(y), (128,))
                j = i if kind == "future" else shuffle[i]
                p = net(x[i])
                dist = (p[:, :-1] - y[j]).square().sum(1).mean()
                risk = torch.nn.functional.smooth_l1_loss(p[:, -1], energy[j] / scale)
                loss = dist / scale + 0.5 * risk
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            weights = {k: v.detach().numpy() for k, v in net.eval().state_dict().items()}
            np.testing.assert_allclose(
                numpy_net(x[:32].numpy(), weights), net(x[:32]).detach().numpy(), atol=1e-5
            )
            np.savez(dest, **weights)
            save(
                note,
                dict(
                    sha=digest(dest),
                    seed=seed,
                    arm=kind,
                    protocol=digest(lock),
                    params=sum(q.numel() for q in net.parameters()),
                    scale=scale,
                    loss=float(loss.detach()),
                ),
            )
            print(seed, kind, float(loss.detach()), flush=True)


class Wrist:
    def __init__(self, root):
        p = root / "wrists"
        m = p / "model"
        self.root = root
        plan = read(p / "plan.json")
        self.checks = plan["templates"]
        assert plan["code"] == digest(p / "library.npz")
        with np.load(p / "library.npz") as d:
            self.z = d["z"]
            self.shape = d["shape"]
            self.ids = d["ids"]
            self.action = d["q"]
            self.gap = d["gap"]
            self.bg = d["bg"]
        lock = m / "training.json"
        cfg = read(lock)
        assert (
            cfg["inputs"] == digest(p / "plan.json")
            and cfg["sha"] == digest(Path(__file__))
            and cfg["table"] == digest(m / "train.npz")
        )
        with np.load(m / "train.npz") as d:
            self.ref = d["ref"]
            self.offset = d["offset"]
            self.sigma = d["sigma"]
        self.proof = {"train": digest(lock)}
        self.models = {}
        for kind in ("future", "permute"):
            self.models[kind] = []
            for seed in FITS:
                f = m / f"{kind}_{seed}.npz"
                r = read(f.with_suffix(".json"))
                assert r["sha"] == digest(f) and r["protocol"] == digest(lock)
                self.proof[f.stem] = r["sha"]
                with np.load(f) as d:
                    self.models[kind].append((dict(d), r["scale"]))

    def actions(self, i):
        path = self.root / f"replay/{self.ids[i]}.npz"
        assert digest(path) == self.checks[str(self.ids[i])]
        with np.load(path) as f:
            return f["actions"]

    def act(self, img, variant):
        z = describe(img, self.bg)
        q = silhouette(img, self.bg)
        a, b, _, _ = candidates(z, self.z)
        if variant == "nearest":
            return self.actions(a[0])
        if variant == "family":
            pool = a[:13]
            gap = np.linalg.norm(self.action[pool, None] - self.action[pool], axis=2)
            total = np.exp(-(gap**2) / 0.8) @ np.exp(-np.arange(len(pool)) * 0.35)
            anchor = pool[np.argmax(total - 0.15 * np.arange(len(pool)))]
            dist = np.linalg.norm(self.action - self.action[anchor], axis=1)
            ids = a[dist[a] < 0.78][:10]
        else:
            use = np.unique(np.r_[a[:10], b[:6]])
            x = pair(
                np.r_[z, q],
                np.c_[self.z[use], self.shape[use]],
                self.action[use],
                self.gap[use],
                self.ref[use],
            )
            x = np.clip((x - self.offset) / self.sigma, -5, 5).astype(np.float32)
            ds = np.linalg.norm((self.z[use] - z) / SCALE, axis=1)
            costs = []
            for weights, scale in self.models["permute" if variant == "permute" else "future"]:
                y = numpy_net(x, weights)
                costs.append(0.6 * y[:, -1] + 0.4 * np.sum(y[:, :-1] ** 2, axis=1) / scale)
            order = use[(np.mean(costs, axis=0) + 0.22 * ds).argsort()]
            if variant in ["future", "permute"]:
                return self.actions(order[0])
            assert variant == "blend"
            dist = np.linalg.norm(self.action - self.action[order[0]], axis=1)
            ids = order[dist[order] < 0.78][:5]
        coords = (self.z[ids, :2] - z[:2]) / 22
        w = convex(coords, np.zeros(2))
        keep = w > 0.01
        w = w[keep]
        return align([self.actions(i) for i in ids[keep]], w / w.sum(), True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    fit(p.parse_args().root)
