"""Posthoc replay of failure rows in the prospective standard PushT comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.border_search import rim
from fiber.contact import load_contact
from fiber.data import SEEDS, Archive
from fiber.evaluate import close_env, make_env, save_result
from fiber.push import frame_loss
from fiber.vision import observe
from scripts.explain_push import delta


def read(tag, seed, split):
    return json.loads((Path("results/pusht") / f"{tag}_s{seed}_{split}_e42.json").read_text())


def optical(image):
    x = observe("push_edge", image[None])[0]
    cap = rim(image)
    if cap is not None and not np.isfinite(x[0]):
        x[:2] = cap
    pixels = int(
        ((image[:, :, 2].astype(float) - image[:, :, 0] > 51) & (image[:, :, 0] < 157)).sum()
    )
    return x, pixels


@torch.no_grad()
def run(db, index, record, seed, tag, out, frames):
    r = record["outcomes"][index]
    row = r["row"]
    folder = out / str(row) / (tag + str(seed))
    folder.mkdir(exist_ok=True, parents=True)
    trace = np.zeros((50, 2), np.float32)
    a = np.array(r["actions"], np.float32)
    trace[: len(a)] = a
    assert hashlib.sha256(trace.tobytes()).hexdigest() == r["actions_sha256"]
    env = make_env("pusht")
    try:
        db.configure(env, row, 25, record["eval_seed"] + index)
        goal = env.goal_state.copy()
        start = db._f["state"][row].copy()
        initial, target = db.frames(np.array([row, row + 25]))
        imgs = [initial]
        path = []
        last = 0
        for i, u in enumerate(a):
            obs, _, done, truncated, info = env.step(u.astype(np.float64))
            y = obs["state"]
            err = delta(y, goal)
            assert done == (err[2] < 20 and err[3] < 20)
            assert not done or i + 1 == len(a)
            if done:
                last = i + 1
            path.append([*err, int(env.n_contact_points), *y.tolist()])
            imgs.append(env.render().copy())
        assert last == r["first_hit"]
    finally:
        close_env(env)
    raw = np.array(path)
    best = int(np.argmin(np.maximum(raw[:, 2], raw[:, 3])))
    codes = [optical(im) for im in imgs]
    g, ng = optical(target)
    history = db.histories(np.array([row]))[0]
    forward = []
    net = load_contact(f"models/contact_{seed}.pt", "cpu")
    for j in range(0, len(a), 25):
        z = codes[j][0].copy()
        u = a[j : j + 25]
        h = history if not j else a[j - 5 : j]
        if not j:
            z[:2] += 1.6 * h[-1]
        if np.isfinite(z).all() and np.isfinite(g).all():

            def tensor(v):
                return torch.tensor(v, dtype=torch.float32)[None]

            final = net.rollout(tensor(z), tensor(h), tensor(u))
            pos, ang = frame_loss(final, tensor(g))
            hand = (final[:, :2] - tensor(g)[:, :2]).norm(dim=-1)
            forward.append(
                [
                    float(hand) * 512 / 224,
                    float(pos.sqrt()) * 512 / 224,
                    float((pos + hand.square()).sqrt()) * 512 / 224,
                    float((ang.sqrt() * 0.5).clamp(max=1).asin() * 360 / math.pi),
                ]
            )
        else:
            forward.append(None)
    record = dict(
        episode=r["episode"],
        row=row,
        start=start.tolist(),
        goal=goal.tolist(),
        first_hit=last,
        success=r["success"],
        seed=seed,
        model=tag,
        closest=best + 1,
        motion=raw.tolist(),
        observed_pixels=[v for z, v in codes],
        goal_pixels=ng,
        forecast=forward,
        actions_sha256=r["actions_sha256"],
    )
    save_result(folder / "summary.json", record)
    if frames:
        for name, img in [("goal", target)] + [(str(i), x) for i, x in enumerate(imgs)]:
            cv2.imwrite(str(folder / (name + ".png")), img[:, :, ::-1])
    print(
        row,
        tag,
        seed,
        last,
        "blue",
        codes[0][1],
        ng,
        "step25",
        raw[min(24, len(a) - 1), :4].round(1),
        "best",
        best + 1,
        raw[best, :4].round(2),
        "end",
        raw[-1, :4].round(1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="+", default=["bridge", "covered"])
    p.add_argument("--split", default="prospective")
    p.add_argument("--frames", action="store_true")
    o = p.parse_args()
    torch.set_num_threads(2)
    out = Path("results/diagnostics") / o.split
    groups = {(tag, s): read(tag, s, o.split) for tag in o.tags for s in SEEDS}
    rows = sorted(
        set(i for d in groups.values() for i, r in enumerate(d["outcomes"]) if not r["success"])
    )
    with Archive("pusht") as db:
        for i in rows:
            assert len({d["outcomes"][i]["row"] for d in groups.values()}) == 1
            for (tag, s), d in groups.items():
                run(db, i, d, s, tag, out, o.frames)
