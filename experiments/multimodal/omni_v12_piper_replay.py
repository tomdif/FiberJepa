"""Collect alternate outcomes on training layouts of the public MuJoCo model.
All inputs to the image selector are RGB and safe recorded commands. Labels
and joint readings stay out of the training features. Simulation use only.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from .omni_v12_piper_grid import digest, key, read, save
from .omni_v12_piper_phase import align, anchors, convex, step
from .omni_v12_piper_retail import build


def describe(im, bg):
    y, x = np.where(np.max(abs(im.astype(np.int16) - bg), axis=2) > 18)
    if len(x) < 20:
        return np.zeros(19)
    xx = np.percentile(x, [2, 98])
    yy = np.percentile(y, [2, 98])
    colors = im[y, x].astype(float)
    band = x[y < yy[0] + 22]
    pos = [np.median(band), yy[0]]
    # Shot scale, aspect, the shape of the projected silhouette and its color.
    p = (x - x.mean()) + 1j * (y - y.mean())
    m = (p**2).mean() / max(1.0, np.mean(abs(p) ** 2))
    return np.r_[
        pos,
        x.mean(),
        y.mean(),
        np.diff(xx),
        np.diff(yy),
        len(x) ** 0.5,
        m.real,
        m.imag,
        np.std(band),
        colors.mean(0),
        colors.std(0),
        np.percentile(colors, 85, axis=0),
    ]


SCALE = np.array(
    [
        30.0,
        35.0,
        26.0,
        32.0,
        19.0,
        27.0,
        22.0,
        0.46,
        0.46,
        12.0,
        38.0,
        38.0,
        38.0,
        33.0,
        33.0,
        33.0,
        54.0,
        54.0,
        54.0,
    ]
)


def candidates(z, library):
    dz = (library - z) / SCALE
    geometry = np.linalg.norm(dz[:, :10], axis=1)
    chroma = np.linalg.norm(dz[:, 10:], axis=1)
    appearance = (geometry**2 + chroma**2) ** 0.5
    return appearance.argsort(), geometry.argsort(), chroma, geometry


class Replay:
    def __init__(self, root):
        images = []
        self.ids = []
        self.actions = []
        self.checks = {}
        layout = read(root / "layout.json")
        expected = digest(root / "layout.json")
        for r in layout["rows"]:
            if r["partition"] != "train":
                continue
            assert r["object_number"] <= 22
            seed = r["seed"]
            path = root / f"replay/{seed}.npz"
            meta = read(path.with_suffix(".json"))
            assert meta["layout"] == expected and meta["archive"] == digest(path)
            if not meta["safe"]:
                continue
            with np.load(path) as f:
                a = f["actions"]
                try:
                    anc = anchors(a)
                except (ValueError, AssertionError):
                    continue
                if np.min(np.diff(anc)) < 1 or not f["flags"][-1, 1]:
                    continue
                images.append(f["initial"])
                self.actions.append(a)
                self.ids.append(seed)
                self.checks[str(seed)] = meta["archive"]
        self.bg = np.median(np.stack(images[::4]), axis=0).astype(np.int16)
        self.z = np.stack([describe(x, self.bg) for x in images])
        print("templates", len(images))

    def phase(self, z, idx):
        ids = idx[:8]
        w = convex(self.z[ids, :2] / 24.0, z[:2] / 24.0)
        use = w > 0.01
        w = w[use]
        return align([self.actions[i] for i in ids[use]], w / w.sum(), True)

    def act(self, x, mode):
        z = describe(x, self.bg)
        idx, geo, _, _ = candidates(z, self.z)
        if mode == "nearest":
            return self.actions[idx[0]]
        if mode == "shape":
            return self.actions[geo[0]]
        if mode == "phase":
            return self.phase(z, idx)
        raise ValueError(mode)


def execute(env, limit, a):
    assert np.isfinite(a).all()
    for t in range(min(limit, len(a))):
        obs, done = env.step(step(a[t], t == len(a) - 1))
        if done:
            break
    return obs, env.grade(), t + 1


def run(a):
    root = a.out
    folder = root / "alternate"
    folder.mkdir(exist_ok=True)
    cfg = read(root / "layout.json")
    lib = Replay(root)
    protocol = dict(
        source=digest(Path(__file__)),
        clock=digest(Path(__file__).with_name("omni_v12_piper_phase.py")),
        layout=digest(root / "layout.json"),
        templates=lib.checks,
        seed=8166,
    )
    lock = folder / f"plan_{a.worker}.json"
    if lock.exists():
        assert read(lock) == protocol
    else:
        save(lock, protocol)
    env, limit = build(a.task, cfg)
    tic = time.perf_counter()
    try:
        for case in cfg["rows"]:
            if case["partition"] != "train" or (case["object_number"] - 1) % 6 != a.worker:
                continue
            s = case["seed"]
            with np.load(root / f"replay/{s}.npz") as f:
                z = describe(f["initial"], lib.bg)
            idx, geo, _, _ = candidates(z, lib.z)
            # Closest available trajectory excluding the exact episode, then
            # local silhouette matches. Do not rank using any trial outcome.
            ids = [j for j in idx if lib.ids[j] != s]
            opts = [j for j in geo[:12] if lib.ids[j] != s and j != ids[0]]
            chosen = [ids[0], int(np.random.default_rng(s + 8166).choice(opts))]
            for j in chosen:
                ref = lib.ids[j]
                dest = folder / f"{s}_{ref}.npz"
                note = dest.with_suffix(".json")
                if note.exists():
                    assert read(note)["archive"] == digest(dest)
                    continue
                obs = env.reset("research", s)
                start = obs.cameras["front"].rgb.copy()
                assert np.linalg.norm(describe(start, lib.bg) - z) < 1.0
                obs, result, n = execute(env, limit, lib.actions[j])
                with dest.open("wb") as f:
                    np.savez_compressed(f, final=obs.cameras["front"].rgb)
                save(
                    note,
                    dict(
                        seed=s,
                        ref=ref,
                        archive=digest(dest),
                        plan=digest(lock),
                        steps=n,
                        input=key(start),
                        safe=bool(result.safety_passed),
                        success=bool(result.success),
                    ),
                )
                print(
                    s,
                    ref,
                    n,
                    int(result.success),
                    int(result.safety_passed),
                    round(time.perf_counter() - tic, 1),
                )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--worker", type=int, required=True)
    run(p.parse_args())
