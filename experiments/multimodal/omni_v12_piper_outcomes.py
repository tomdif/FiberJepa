"""Build a pixel/action-only intervention table from the public simulator.
Final simulator grades are never response variables. Learn a common image
basis from observed changes and predict the end of each arm motion primitive.
"""

import argparse
from pathlib import Path

import numpy as np

from .omni_v12_piper_grid import digest, read, save
from .omni_v12_piper_replay import SCALE, Replay, anchors, describe


def silhouette(x, bg):
    mask = np.max(abs(x.astype(np.int16) - bg), axis=2) > 18
    return np.sqrt(mask.reshape(12, 40, 16, 40).mean((1, 3))).reshape(-1)


def commands(a):
    t = anchors(a)
    times = np.interp(np.linspace(0, 5, 21), np.arange(6), t).round().astype(int)
    q = a[times].reshape(len(times), 2, 7)
    side = int(np.argmax(np.ptp(q[:, :, 6], axis=0)))
    return np.r_[side, np.diff(t) / 600, q[:, side].reshape(-1)]


def contrast(z, b, a):
    x = (z - b) / SCALE
    attributes = b[4:10] / SCALE[4:10]
    return np.r_[
        x, abs(x), np.linalg.norm(x[10:]), np.linalg.norm(x[:4]), attributes, z[:4] / [256, 240, 256, 240], a
    ]


def fit(root):
    lib = Replay(root)
    folder = root / "outcome"
    folder.mkdir(exist_ok=True)
    cfg = read(root / "layout.json")
    src = [r["seed"] for r in cfg["rows"] if r["partition"] == "train"]
    alts = sorted((root / "alternate").glob("[0-9]*.npz"))
    assert len(alts) == 2 * len(src) and len(src) == 378
    raw = {}
    u = np.stack([commands(a) for a in lib.actions])
    lookup = {n: i for i, n in enumerate(lib.ids)}
    frames = []
    ends = []
    features = []
    cases = []
    teachers = []
    hashes = {}
    for seed in src:
        f = root / f"replay/{seed}.npz"
        note = read(f.with_suffix(".json"))
        assert note["archive"] == digest(f)
        with np.load(f) as q:
            x = q["initial"]
            z = describe(x, lib.bg)
            raw[seed] = z
            frames.append(silhouette(x, lib.bg))
            if seed in lookup:
                j = lookup[seed]
                assert np.allclose(z, lib.z[j])
                features.append(contrast(z, z, u[j]))
                ends.append(silhouette(q["final"], lib.bg))
                cases.append(seed)
                teachers.append(True)
                hashes[f.stem] = note["archive"]
    for f in alts:
        note = read(f.with_suffix(".json"))
        assert note["archive"] == digest(f)
        sid, ref = note["seed"], note["ref"]
        j = lookup[ref]
        assert sid != ref and sid in raw
        with np.load(f) as q:
            ends.append(silhouette(q["final"], lib.bg))
        cases.append(sid)
        teachers.append(False)
        features.append(contrast(raw[sid], lib.z[j], u[j]))
        hashes[f.stem] = note["archive"]
    t = np.array(teachers)
    start = np.stack(frames)
    end = np.stack(ends)
    # A shared low-rank visual encoding for both sides of a transition.
    # The destination prototype is the common terminal foreground pattern
    # of teacher episodes. No episode is selected by reward.
    anchors0 = np.concatenate([start, end])
    mean = anchors0.mean(0)
    _, _, basis = np.linalg.svd(anchors0 - mean, full_matrices=False)
    basis = basis[:40]
    latent = (end - mean) @ basis.T
    goal = (np.median(end[t], axis=0) - mean) @ basis.T
    energy = np.linalg.norm(latent - goal, axis=1)
    print("pairs", len(t), t.sum(), "energy", np.percentile(energy, [10, 50, 90]))
    x = np.stack(features)
    norm = np.maximum(0.12, x.std(0))
    # Keep the trajectory identity while prioritizing state deviations.
    norm[50:] *= 5.0
    offset = x.mean(0)
    dst = folder / "features.npz"
    assert not dst.exists()
    np.savez(
        dst,
        bg=lib.bg,
        source_z=lib.z,
        ids=lib.ids,
        commands=u,
        start=start,
        end=end,
        pca=basis,
        mean=mean,
        z=latent,
        goal=goal,
        x=np.clip((x - offset) / norm, -5, 5),
        sigma=norm,
        offset=offset,
        cases=cases,
        teacher=t,
    )
    save(
        folder / "receipt.json",
        dict(
            source=digest(Path(__file__)), sha=digest(dst), layout=digest(root / "layout.json"), checks=hashes
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    fit(p.parse_args().root)
