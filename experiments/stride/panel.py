"""Select pickup-centered clips with the upstream grasp rule and check identity.

Only the evaluator consumes simulator state. The window has twenty frames,
with the first as context and the last as the visual goal.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

DEV, RESERVE = 651380, 810237
WINDOW = 20
KEYS = ("pixels", "qpos", "qvel", "privileged_block_0_pos", "privileged_block_0_quat")
ARCHIVE = Path("data/ogbench/cube_single_expert.h5")


def pick(z, contact):
    airborne = np.flatnonzero(z >= z[0] + 0.02)
    if not len(airborne):
        return None
    touched = np.flatnonzero(contact[: airborne[0] + 1] >= 0.5)
    if not len(touched):
        return None
    # Start of last uninterrupted contact run leading to the first lift.
    j = int(touched[-1])
    while j > 0 and contact[j - 1] >= 0.5:
        j -= 1
    start = j - WINDOW // 2
    if start < 0 or start + WINDOW > len(z):
        return None
    return start


def choose(h5, public, split):
    from fiber.data import DEFAULT_PREFIX, Episodes

    lengths = h5["ep_len"][:]
    all_eps = Episodes(lengths, DEFAULT_PREFIX["cube"], "cube")
    if not np.array_equal(h5["ep_offset"][:], all_eps.offsets):
        raise ValueError("Unexpected episode offsets")
    public_rows = {
        int(v) + 9800: int(s)
        for v, s in zip(public["episodes_idx"], public["start_steps"], strict=True)
    }
    if len(public_rows) != 50:
        raise ValueError("Repeated public source")
    reserved = np.arange(9800, 10000)
    if split == "dev":
        pool = np.flatnonzero((all_eps.offsets >= DEFAULT_PREFIX["cube"]) & ~all_eps.ban)
        pool = np.setdiff1d(pool, np.r_[reserved, all_eps.audit, all_eps.extra])
        rng, limit = DEV, 40
    elif split == "reserve":
        pool = np.setdiff1d(reserved, np.r_[list(public_rows), np.flatnonzero(all_eps.ban)])
        rng, limit = RESERVE, 100
    elif split == "public":
        pool = list(public_rows)
        rng, limit = None, 50
    else:
        raise ValueError(split)
    if rng is not None:
        pool = np.random.default_rng(rng).permutation(pool)
    z = h5["privileged_block_0_pos"][:, 2]
    jaw = h5["proprio_gripper_contact"][:, 0]
    selected = []
    for ep in pool:
        off = int(all_eps.offsets[ep])
        e = slice(off, off + int(lengths[ep]))
        at = pick(z[e], jaw[e])
        if split == "public" and at != public_rows[ep]:
            raise ValueError(f"Grasp convention {at} vs {public_rows[ep]}")
        if at is None:
            continue
        if all_eps.train_mask[ep] or (split != "public" and ep in public_rows):
            raise ValueError("Source overlap")
        selected.append((int(ep), at, off + at))
        if len(selected) == limit:
            break
    if len(selected) != limit:
        raise ValueError(f"Insufficient clips {len(selected)}/{len(pool)}")
    return selected


def data(split):
    import h5py
    import hdf5plugin  # noqa: F401
    import torch

    from fiber.hbench import load_raw

    ref = load_raw("cube")
    rows = []
    with h5py.File(ARCHIVE, "r") as f:
        choices = choose(f, ref, split)
        for k, (_, _, first) in enumerate(choices):
            episode = {}
            for key in KEYS:
                pair = f[key][[first, first + WINDOW - 1]]
                x = torch.as_tensor(np.ascontiguousarray(pair))
                if key == "pixels":
                    x = x.permute(0, 3, 1, 2)
                if split == "public":
                    orig = ref["data"][k][key][[0, -1]]
                    if not torch.equal(orig, x):
                        raise ValueError(f"Different public {key} {k}")
                episode[key] = x
            rows.append(episode)
    if split == "public":
        return ref
    return dict(
        data=rows,
        columns=list(KEYS),
        episodes_idx=[x[0] for x in choices],
        start_steps=[x[1] for x in choices],
        goal_offset_steps=WINDOW,
        eval_budget=30,
    )


def identity(raw):
    rows = []
    for episode, ep, start in zip(
        raw["data"], raw["episodes_idx"], raw["start_steps"], strict=True
    ):
        h = hashlib.sha256()
        for key in KEYS:
            h.update(episode[key][[0, -1]].contiguous().numpy().tobytes())
        rows.append(dict(episode=int(ep), start=int(start), pair=h.hexdigest()))
    return rows


if __name__ == "__main__":
    for key in ["public", "dev"]:
        row = identity(data(key))
        print(key, len(row), row[0])
