"""Two-link visual latent for Reacher. Infer the line through the fixed point
and then the second line through its outer end. Fit dynamics exclusively to
RGB-derived angles and issued controls. No physics coordinates or rewards.
"""

from pathlib import Path

import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read
from .omni_v12_pfi_split import OUT, register

DATA = Path("scratch/v12_additional/reacher")
FOLDER = OUT / "reacher/rotation"
RADIUS = 21.6


def turn(a):
    return np.arctan2(np.sin(a), np.cos(a))


def angles(rgb, radius=RADIUS):
    # A line through the stationary end gives an ordered orientation.
    n = len(rgb)
    red = rgb[..., 0].astype(np.int16) - rgb[..., 2]
    b, y, x = np.nonzero(red > 28)
    v = np.clip((red[b, y, x] - 24) * 0.014, 0.0, 1.0)
    x = x - 55.5
    y = y - 55.5
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    near = (r >= 3.0) & (r < radius - 2.6)
    ix = ((theta + np.pi) * (64 / np.pi)).astype(int) % 128
    h = np.bincount((b * 128 + ix)[near], weights=v[near], minlength=n * 128).reshape(n, 128)
    hist = h.copy()
    for j in range(1, 5):
        hist += (np.roll(h, j, axis=1) + np.roll(h, -j, axis=1)) * (1 - j / 5.0)
    a = (hist.argmax(1) + 0.5) * np.pi / 64.0 - np.pi

    def sum_(z):
        return np.bincount(b, weights=z, minlength=n)

    def axis(u, w, m):
        return np.arctan2(sum_(m * w), sum_(m * u))

    for j in range(2):
        c = np.cos(a)[b]
        s = np.sin(a)[b]
        d = np.abs(x * s - y * c)
        m = v * near * (x * c + y * s > 0) * np.clip((3.4 - j * 0.55 - d) * 1.2, 0.0, 1.0)
        a = axis(x, y, m * r)
    c = np.cos(a)[b]
    s = np.sin(a)[b]
    t = x * c + y * s
    d = x * (-s) + y * c
    away = np.hypot(t - np.clip(t, 0.0, radius), d)
    dx = t - radius
    r2 = np.hypot(dx, d)
    value = v * np.clip(away - 1.1, 0.0, 1.0) * (r2 > 2.0)
    q = axis(dx, d, value * r2)
    m = value * np.clip(4 - np.abs(dx * np.sin(q)[b] - d * np.cos(q)[b]), 0.0, 1.0)
    q = axis(dx, d, m * r2)
    return np.stack([a, q], 1)


def one(rgb):
    import cv2

    return angles(cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA)[None])[0]


def prepare():
    FOLDER.mkdir(parents=True, exist_ok=True)
    spec, ids = register("reacher")
    index = ROOT / "reacher/index.json"
    assert read(DATA / "progress.json") == dict(processed=1024, split=file_digest(index))
    length = np.asarray(read(index)["lengths"])
    assert np.all(length == 201)
    d = FOLDER / "measured.npz"
    path = FOLDER / "motion.json"
    if path.exists():
        assert read(path)["sha"] == file_digest(d) and read(path)["code"] == file_digest(Path(__file__))
        return
    rgb = np.load(DATA / "rgb.npy", "r")
    actions = np.load(DATA / "actions.npy", "r")
    rows = (ids[:, None] * 201 + np.arange(201)).reshape(-1)
    z = []
    for j in range(0, len(rows), 512):
        q = angles(rgb[rows[j : j + 512]])
        z.append(q)
        if j % 25600 == 0:
            print(j, q[0], flush=True)
    a = actions[rows].reshape(-1, 201, 2)[:, :-1]
    z = np.concatenate(z).reshape(-1, 201, 2)
    np.savez(d, z=z, u=a)
    save_json(
        path,
        dict(
            code=file_digest(Path(__file__)),
            sha=file_digest(d),
            split=file_digest(OUT / "reacher/panels.json"),
            episodes=len(ids),
            frames=len(rows),
        ),
    )
    print("angles", np.round(np.percentile(z.reshape(-1, 2), [0, 5, 25, 50, 75, 95, 100], axis=0), 3))
    dz = turn(np.diff(z, axis=1))
    print("speed", np.round(np.percentile(np.abs(dz.reshape(-1, 2)), [25, 50, 75, 95, 99, 100], axis=0), 4))
    for shift in [-2, -1, 0, 1, 2, 3]:
        y = dz[:, 4:-4]
        x = a[:, 4 - shift : -4 - shift]
        valid = (abs(y) < 0.2).all(-1)
        print("response", shift, np.round(np.linalg.lstsq(x[valid], y[valid], rcond=None)[0], 5))


if __name__ == "__main__":
    prepare()
