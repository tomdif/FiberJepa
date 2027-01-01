"""Local visual displacement to grasp command, simulation only.
A differential is fit between pairs of teacher trajectories on training products.
The two uncalibrated wrist cameras at reset can disambiguate apparent object
motion due to depth. Compare front only and shuffled wrist correspondences.
"""

import argparse
from pathlib import Path

import numpy as np

from .omni_v12_piper_consistent import silhouette
from .omni_v12_piper_fork import Fork
from .omni_v12_piper_phase import anchors
from .omni_v12_piper_retail import digest, read, save
from .omni_v12_piper_servo import solve

MODES = ["front", "both", "shuffle"]


def outline(image, bg):
    # No object ID or extrinsics. Estimate the top edge and center of mass.
    y, x = np.nonzero(abs(image.astype(float) - bg).max(2) > 17)
    if len(x) < 15:
        return np.zeros(10)
    top, low = np.quantile(y, [0.02, 0.98])
    band = x[y <= top + 6]
    left, right = np.quantile(x, [0.02, 0.98])
    return np.array(
        [np.median(band), top, x.mean(), y.mean(), left, right, low, np.sqrt(len(x)), band.std(), 1.0]
    )


def feature(front, side):
    # Use only shape and location, preserving separate camera origins.
    return np.concatenate(
        [
            front[:, :9] / [24, 24, 30, 25, 22, 25, 30, 0.5, 0.5],
            side / [12, 12, 14, 14, 14, 14, 14, 20, 8, 1],
        ],
        1,
    )


def fit(root):
    folder = root / "parallax"
    folder.mkdir(exist_ok=True)
    spec = read(root / "wrists/plan.json")
    f = root / "wrists/library.npz"
    assert digest(f) == spec["code"]
    with np.load(f) as d:
        ids, q, front = d["ids"], d["q"], d["shape"]
    w = []
    for i in ids:
        f = root / f"replay/{i}.npz"
        assert digest(f) == spec["templates"][str(i)]
        with np.load(f) as d:
            assert d["idx"][0] == 0
            w.append(d["wrist"][0].copy())
    w = np.stack(w)
    bg = np.median(w[::7], axis=0)

    header = {}
    weights = dict(bg=bg)
    mask = np.zeros(len(ids), bool)
    mask[np.random.default_rng(65313).permutation(len(ids))[: len(ids) // 3]] = True
    idx = {int(i): j for j, i in enumerate(ids)}
    for side in range(2):
        k = side * 7
        arm = np.nonzero((abs(q[:, k : k + 6]).max(1) > 0.5) & (abs(q[:, 7 - k : 13 - k]).max(1) < 0.1))[0]
        assert len(arm) > 500
        v = np.stack([outline(x[side], bg[side]) for x in w])
        x = feature(front, v)
        weights[f"x_{side}"] = x
        src, donor = np.array(
            [
                (idx[a], idx[b])
                for a, b in spec["rows"]
                if idx[a] in arm and idx[b] in arm and np.linalg.norm(q[idx[a]] - q[idx[b]]) < 0.86
            ]
        ).T
        held = mask[src] & mask[donor]
        train = ~(mask[src] | mask[donor])
        assert (
            set(np.r_[src[train], donor[train]]).isdisjoint(np.r_[src[held], donor[held]]) and held.sum() > 50
        )
        true = q[src, k : k + 6] - q[donor, k : k + 6]

        def error(d):
            return float(np.mean(np.linalg.norm(true[held] - d, axis=1)))

        report = dict(n=len(src), valid=int(held.sum()), train=int(train.sum()), unchanged=error(0.0))
        for mode in MODES:
            dx = x[src] - x[donor]
            if mode == "front":
                dx[:, 9:] = 0
            if mode == "shuffle":
                # Shuffle independently in train / validation / remaining.
                for test in [held, train, ~(held | train)]:
                    dx[test, 9:] = np.random.default_rng(8911).permutation(dx[test, 9:])
            trials = {}
            for rho in [0.1, 1.0, 10.0, 100.0]:
                m = solve(dx[train], true[train], rho)
                trials[rho] = error(dx[held] @ m)
            penalty = min(trials, key=trials.get) if mode != "shuffle" else report["both"]["penalty"]
            weights[f"{mode}_{side}"] = solve(dx, true, penalty)
            report[mode] = dict(penalty=penalty, error=trials[penalty])
        header[str(side)] = report
        print(side, report, flush=True)
    target = folder / "fit.npz"
    assert not target.exists()
    np.savez_compressed(target, **weights)
    save(
        folder / "plan.json",
        dict(
            source=digest(Path(__file__)),
            coef=digest(target),
            data=digest(root / "wrists/plan.json"),
            validation=header,
            note="No grade, object name, depth or pose used as regression targets. Demonstration library filtered on safety. Both endpoints held out for penalty choice. Final fit uses all eligible pairs.",
        ),
    )


def amend(seq, delta):
    _, close, closed, opening, _, _ = anchors(seq)
    k = 7 * int(np.ptp(seq[:, 13]) > np.ptp(seq[:, 6]))
    # Smooth angular offsets restricted to the grasp neighborhood.
    t = np.arange(len(seq))
    r = np.clip(np.minimum((t - close + 170) / 170, (closed + 230 - t) / 165), 0.0, 1.0)
    move = np.clip(delta, -0.09, 0.09)
    move = move * min(0.112 / max(np.linalg.norm(move), 1.0e-8), 1.0)
    y = seq.copy()
    y[:, k : k + 6] += (r * r * (3 - 2 * r))[:, None] * move
    assert (
        opening > closed + 230 and np.array_equal(y[0], seq[0]) and np.array_equal(y[opening:], seq[opening:])
    )
    assert np.array_equal(y[:, [6, 13]], seq[:, [6, 13]]) and abs(np.diff(y - seq, axis=0)).max() < 0.001
    return y


class Parallax(Fork):
    def __init__(self, root):
        super().__init__(root)
        spec = read(root / "parallax/plan.json")
        path = root / "parallax/fit.npz"
        assert spec["source"] == digest(Path(__file__)) and spec["coef"] == digest(path)
        self.proof["parallax"] = digest(root / "parallax/plan.json")
        with np.load(path) as d:
            self.extra = dict(d)

    def choose(self, state, mode):
        sequence, info = super().choose(state, "select")
        if mode == "select":
            return sequence, info
        k = int(np.ptp(sequence[:, 13]) > np.ptp(sequence[:, 6]))
        ref = self.extra[f"x_{k}"]
        original = (
            np.array(info["weights"]) @ ref[[np.flatnonzero(self.ids == v)[0] for v in info["templates"]]]
        )
        wrist = outline(self.wrist[k], self.extra["bg"][k])
        view = silhouette(self.rgb, self.bg)
        x = feature(view[None], wrist[None])[0]
        correction = (x - original) @ self.extra[f"{mode}_{k}"]
        info.update(shift=correction.tolist(), arm=k)
        return amend(sequence, correction * 0.90), info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    fit(p.parse_args().root)
