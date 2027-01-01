"""Single-image plan with one pre-grip image for the public PiPER simulator.

Observe the wrist at a fixed point of the approach. The donor and actual
camera have received exactly the same commanded prefix. Estimate a small
correction from that difference using held-out replay interventions. Only
recorded commands define the displacement targets, with no simulator labels.
Nothing in this module communicates with a physical controller.
"""

import argparse
from pathlib import Path

import numpy as np

from .omni_v12_piper_fork import Fork
from .omni_v12_piper_phase import anchors
from .omni_v12_piper_retail import digest, read, save
from .omni_v12_piper_wrist import clock


def field(x, y):
    # Local brightness transport, normalized by edge strength. Compare at
    # two scales so that we retain small shifts at silhouette boundaries.
    out = []
    for factor in [2, 5]:
        h, w = 120 // factor, 160 // factor
        a, b = np.stack([x, y]).astype(float).reshape(2, h, factor, w, factor, 3).mean((2, 4)) / 255.0
        mean = (a + b) / 2
        dy, dx = np.gradient(mean, axis=(0, 1))
        diff = b - a
        u = np.stack([np.sum(v * diff, axis=2) for v in [dx, dy]] + [np.sum(dx * dx + dy * dy, axis=2)], -1)
        u = u.reshape(6, h // 6, 8, w // 8, 3).mean((1, 3))
        out.extend((u[:, :, :2] / (u[:, :, 2:] + 0.006)).reshape(-1))
    return np.asarray(out)


def table(root):
    p = root / "wrists"
    ref = read(p / "plan.json")
    assert ref["code"] == digest(p / "library.npz")
    with np.load(p / "library.npz") as d:
        q = d["q"]
        ids = d["ids"].tolist()
        views = d["views"]
    move = []
    image = []
    twin = []
    for j, k in ref["rows"]:
        i = ids.index(j)
        r = ids.index(k)
        if np.linalg.norm(q[i] - q[r]) > 0.86:
            continue
        a = q[i, :14] - q[r, :14]
        a[[6, 13]] = 0
        f = p / f"views/{j}_{k}.npz"
        check = read(f.with_suffix(".json"))
        assert check["archive"] == digest(f) and check["plan"] == digest(p / "plan.json")
        if check["ended"]:
            continue
        with np.load(f) as d:
            feat = field(views[r], d["view"])
        image.append(feat)
        move.append(a)
        twin.append((j, k))
    return (
        np.stack(image),
        np.stack(move),
        np.stack(twin),
        dict(library=ref["code"], paired=digest(p / "plan.json"), n=len(move)),
    )


def solve(x, y, penalty):
    # Force an identical wrist view to imply zero correction.
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * penalty, x.T @ y)


def train(root):
    folder = root / "servo"
    folder.mkdir(exist_ok=True)
    x, y, ids, spec = table(root)
    assert len(x) > 350
    path = folder / "servo.npz"
    lock = folder / "plan.json"
    if lock.exists():
        assert digest(path) == read(lock)["sha"] and digest(Path(__file__)) == read(lock)["source"]
        return
    keys = np.unique(ids)
    test = np.random.default_rng(85912).permutation(keys)[: len(keys) // 3]
    held = np.isin(ids, test)
    val = held.all(1)
    use = ~held.any(1)
    assert val.sum() > 30 and set(ids[use].flatten()).isdisjoint(set(ids[val].flatten()))
    rng = np.random.default_rng(24440)
    results = {}

    def error(d):
        return np.round(np.mean(np.linalg.norm(y[val] - d, axis=1)), 6).item()

    for strength in [0.25, 1.0, 4.0, 16.0, 64.0]:
        w = solve(x[use], y[use], strength)
        results[str(strength)] = error(x[val] @ w)
    ridge = float(min(results, key=results.get))
    shuffled = rng.permutation(len(y))
    np.savez(path, actual=solve(x, y, ridge), shuffle=solve(x, y[shuffled], ridge))
    spec.update(
        source=digest(Path(__file__)),
        sha=digest(path),
        penalty=ridge,
        n_train=int(use.sum()),
        n_val=int(val.sum()),
        unchanged=error(0),
        scores=results,
        target="Command deviation at grip on similar trajectories. Same commanded approach with another training layout. Development split holds out both IDs. All pairs used for final fit.",
    )
    save(lock, spec)
    print(spec, flush=True)


def adjust(seq, t, delta, quantity, limit):
    a, b, c, d, e, f = anchors(seq)
    assert 0 < t < b and d > c + 60
    side = 7 * int(np.ptp(seq[:, 13]) > np.ptp(seq[:, 6]))
    correction = np.zeros(14)
    # Keep endpoints and gripper profile unchanged. Cap angular displacement.
    z = delta[side : side + 6]
    correction[side : side + 6] = quantity * z * min(0.122 / max(np.linalg.norm(z), 1e-7), 1.0)
    k = np.arange(len(seq))
    # Counters start at the first unexecuted action. Smoothly remove the
    # adjustment after lifting. Keep it constant throughout jaw closure.
    fac = np.clip(np.minimum((k - t) / (b - t), (c + 175 - k) / 120), 0.0, 1.0)
    offset = (fac * fac * (3 - 2 * fac))[:, None] * correction
    # Retain exact clock and rate. Scale down if the offset is too rapid.
    rate = np.max(abs(np.diff(offset, axis=0)))
    adj = seq + offset * min(0.0028 / max(rate, 1e-8), 1.0)
    assert np.array_equal(adj[:t], seq[:t]) and np.array_equal(adj[-1], seq[-1])
    assert np.array_equal(adj[:, [6, 13]], seq[:, [6, 13]]) and len(adj) < limit and np.isfinite(adj).all()
    return adj


class Servo(Fork):
    def __init__(self, root):
        super().__init__(root)
        path = root / "servo/servo.npz"
        spec = read(path.with_name("plan.json"))
        assert spec["source"] == digest(Path(__file__)) and spec["sha"] == digest(path)
        self.proof["servo"] = digest(path)
        with np.load(path) as d:
            self.mapper = dict(d)
        with np.load(root / "wrists/library.npz") as d:
            self.demo = d["views"]

    def take(self, x):
        z, use, cost, result = self.forecast(x)
        u, diff = result["paired"]
        idx = np.argmin(cost - 0.52 * u.max(1))
        j = use[idx]
        seq = self.actions(j)
        index, side = clock(seq)
        return seq, j, 100 * index, side


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    train(**vars(p.parse_args()))
