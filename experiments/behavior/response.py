"""Identify R1Pro camera and arm response from public task demonstrations.

A rotation factor per measured joint and a learned link vector per factor.
All positions are in the moving robot frame. The fourth trunk joint is
stationary in these demonstrations, and kept at zero by the policy.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HEAD = "observation.robot2cam_pose.zed_link_camera_0"
SPLIT = 160
TRUNK = (2, 2, -2)
AXES = (1, -1, 2, -2, 3, -3)


def demonstrations(root):
    import pyarrow.parquet as pq

    files = sorted((root / "data/chunk-000").glob("file-*.parquet"))
    columns = [
        "action",
        "observation.state",
        HEAD,
        "episode_index",
        "next.terminated",
        "frame_index",
    ]
    table = pq.read_table(files, columns=columns)

    def matrix(k):
        return table[k].combine_chunks().values.to_numpy().reshape(len(table), -1)

    x = dict(
        action=matrix("action"),
        state=matrix("observation.state"),
        head=matrix(HEAD),
        episode=table["episode_index"].to_numpy(),
        done=table["next.terminated"].to_numpy(),
        frame=table["frame_index"].to_numpy(),
    )
    if x["state"].shape != (429928, 61) or x["action"].shape != (429928, 23):
        raise ValueError("Unexpected demonstration dimensions")
    if not np.array_equal(np.unique(x["episode"]), np.arange(200)):
        raise ValueError("Expected all 200 public demonstrations")
    return x


def cross(axis):
    a = np.asarray(axis)
    vec = np.eye(3)[np.abs(a) - 1] * np.sign(a)[..., None]
    return np.cross(vec[..., None, :], np.eye(3)).swapaxes(-1, -2)


def turns(q, axes):
    """B x J angles to B x J x 3 x 3 axis rotations."""
    K = cross(axes)
    theta = np.asarray(q)[..., None, None]
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def cumulative(q, axes):
    delta = turns(q, axes)
    state = np.broadcast_to(np.eye(3), (*q.shape[:-1], 3, 3))
    parts = [state]
    for step in np.moveaxis(delta, -3, 0):
        state = state @ step
        parts.append(state)
    return np.stack(parts, -3)


def prefixes(q):
    """All possible signed coordinate-axis choices for a short joint sequence."""
    axes = np.array(list(itertools.product(AXES, repeat=q.shape[1])))
    values = turns(q[:, None, :], axes)
    out = values[:, :, 0]
    for i in range(1, q.shape[1]):
        out = out @ values[:, :, i]
    return axes, out.transpose(1, 0, 2, 3)


def arm_axes(q, r):
    """Exact discrete search by matching partial rotation products at the wrist.

    Use three proximal and four distal axes. The neutral wrist faces down.
    Resolve its small residual orientation after selecting the best axes.
    """
    torso = cumulative(q[:, :3], TRUNK)[:, -1]
    target = torso.swapaxes(1, 2) @ r @ np.diag([-1.0, 1.0, -1.0])
    first, a = prefixes(q[:, 3:6])
    last, b = prefixes(q[:, 6:])
    x = a.swapaxes(-2, -1) @ target
    score = x.reshape(len(a), -1) @ b.reshape(len(b), -1).T
    i, j = np.unravel_index(np.argmax(score), score.shape)
    return [*TRUNK, *map(int, first[i]), *map(int, last[j])]


def forward(q, params):
    mats = cumulative(np.asarray(q), params["axes"])
    pos = (mats @ np.asarray(params["links"])[..., None])[..., 0].sum(-2)
    return pos, mats[..., -1, :, :] @ params["tool"]


def fit_pose(q, poses, train, arm):
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(468)
    ids = np.flatnonzero(train)
    sampled = rng.choice(ids, size=min(len(ids), 24000), replace=False)
    rot = Rotation.from_quat(poses[sampled, 3:]).as_matrix()
    sub = q[sampled].astype(float)
    axes = arm_axes(sub[:128], rot[:128]) if arm else list(TRUNK)
    mats = cumulative(sub, axes)
    tool = Rotation.from_matrix(mats[:, -1].swapaxes(1, 2) @ rot).mean().as_matrix()
    basis = mats.transpose(0, 2, 1, 3).reshape(len(sub) * 3, -1)
    links = np.linalg.lstsq(basis, poses[sampled, :3].ravel(), rcond=1e-6)[0].reshape(-1, 3)
    return dict(axes=axes, tool=tool.tolist(), links=links.tolist())


def evaluate(q, poses, params):
    from scipy.spatial.transform import Rotation

    pts, r = forward(q, params)
    rot = Rotation.from_quat(poses[:, 3:]).as_matrix()
    ang = np.rad2deg(Rotation.from_matrix(r @ rot.swapaxes(1, 2)).magnitude())
    err = np.linalg.norm(pts - poses[:, :3], axis=1) * 1000
    return dict(
        n=len(q),
        millimeters=np.percentile(err, [50, 95, 99, 100]).round(5).tolist(),
        degrees=np.percentile(ang, [50, 95, 99, 100]).round(5).tolist(),
    )


def identify(data):
    train = data["episode"] < SPLIT
    st = data["state"]
    joints = st[:, 53:56]
    record = {}
    for label, qs, target in (
        ("head", joints, data["head"]),
        ("left", np.column_stack((joints, st[:, 3:10])), st[:, 17:24]),
        ("right", np.column_stack((joints, st[:, 28:35])), st[:, 42:49]),
    ):
        params = fit_pose(qs, target, train, label != "head")
        stats = evaluate(qs[~train], target[~train], params)
        print(label, params["axes"], stats, flush=True)
        record[label] = dict(**params, validation=stats)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("demos"))
    p.add_argument("--out", type=Path, default=Path("models/behavior/response.json"))
    args = p.parse_args()
    result = identify(demonstrations(args.root))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
