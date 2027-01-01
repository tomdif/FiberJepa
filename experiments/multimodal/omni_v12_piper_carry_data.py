"""Counterfactual transport clips on the original training products in MuJoCo.
Save only RGB and command references. No grade, contact or state in training.
Replay both transport arcs from the same initial placement and grip commands.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from .omni_v12_piper_clearance import carry
from .omni_v12_piper_phase import anchors, step
from .omni_v12_piper_rich import build, digest, read, save


def design(root):
    spec = read(root / "wrists/plan.json")
    cfg = read(root / "layout.json")
    assert digest(root / "layout.json") == spec["layout"]
    train = {r["seed"] for r in cfg["rows"] if r["partition"] == "train"}
    assert not any(k not in train for t in spec["rows"] for k in t)
    # Distant and close donors are interleaved in the existing manifest.
    # Randomly pick one donor per training start. Rotate order so each
    # worker has an early mix of all products.
    rng = np.random.default_rng(71635)
    rows = spec["rows"]
    chosen = []
    for i in range(0, len(rows), 2):
        assert rows[i][0] == rows[i + 1][0]
        chosen.append(rows[i + int(rng.integers(2))])
    rng.shuffle(chosen)
    assert len(set(x[0] for x in chosen)) == len(chosen)
    m = dict(
        source=digest(Path(__file__)),
        replay=digest(root / "wrists/plan.json"),
        rows=chosen,
        variants=["blend", "raise"],
        deps={
            k: digest(Path(__file__).with_name(f"omni_v12_piper_{k}.py"))
            for k in ["rich", "clearance", "phase"]
        },
    )
    p = root / "fates/plan.json"
    if p.exists():
        assert read(p) == m
    else:
        save(p, m)
    return m, spec["templates"]


def run(task, root, part):
    plan, checks = design(root)
    if part < 0:
        return
    lock = digest(root / "fates/plan.json")
    env, limit = build(task, read(root / "layout.json"))
    folder = root / "fates/views"
    folder.mkdir(exist_ok=True, parents=True)
    tick = time.monotonic()
    try:
        for n, (seed, ref) in enumerate(plan["rows"][part::12]):
            p = folder / f"{seed}.npz"
            meta = p.with_suffix(".json")
            if meta.exists():
                assert read(meta)["sha"] == digest(p) and read(meta)["plan"] == lock
                continue
            replay = root / f"replay/{ref}.npz"
            assert digest(replay) == checks[str(ref)]
            with np.load(replay) as a:
                base = a["actions"]
            side = ["left_wrist", "right_wrist"][int(np.ptp(base[:, 13]) > np.ptp(base[:, 6]))]
            rgb = []
            w = []
            counts = []
            for variant in plan["variants"]:
                act = carry(base, variant)
                assert len(act) < limit
                _, _, closed, opening, opened, end = anchors(act)
                idx = {int(closed + (opening - closed) * k) for k in [0.33, 0.72, 1.0]}
                x = []
                u = []
                obs = env.reset("research", seed)
                x.append(obs.cameras["front"].rgb[::4, ::4].copy())
                u.append(obs.cameras[side].rgb[::4, ::4].copy())
                for j, row in enumerate(act):
                    if j in idx:
                        x.append(obs.cameras["front"].rgb[::4, ::4].copy())
                        u.append(obs.cameras[side].rgb[::4, ::4].copy())
                    obs, done = env.step(step(row, j == len(act) - 1))
                    if done:
                        break
                counts.append(j + 1)
                while len(x) < 5:
                    x.append(obs.cameras["front"].rgb[::4, ::4].copy())
                    u.append(obs.cameras[side].rgb[::4, ::4].copy())
                rgb.append(np.stack(x))
                w.append(np.stack(u))
            tmp = p.with_suffix(".tmp")
            with tmp.open("wb") as out:
                np.savez_compressed(out, front=np.stack(rgb), wrist=np.stack(w))
            tmp.replace(p)
            save(meta, dict(sha=digest(p), seed=seed, donor=ref, steps=counts, plan=lock))
            if n % 10 == 0:
                print(n + 1, seed, counts, round(time.monotonic() - tick, 2), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--part", type=int, choices=range(-1, 12), required=True)
    run(**vars(p.parse_args()))
