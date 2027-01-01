"""Gather alternate wrist views on public training layouts in simulation.
Replay only the approach, ending at a fixed pre-grip time on the donor clock.
The sensor readout is the supervision. The simulation grade is never queried.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from .omni_v12_piper_consistent import Compatible
from .omni_v12_piper_phase import anchors, step
from .omni_v12_piper_replay import candidates
from .omni_v12_piper_retail import build, digest, key, read, save


def clock(a):
    events = anchors(a)
    index = int((events[1] - 20) // 100)
    assert index >= 1
    side = int(np.abs(np.diff(a[:, 13])).max() > np.abs(np.diff(a[:, 6])).max())
    return index, side


def prepare(root):
    folder = root / "wrists"
    folder.mkdir(exist_ok=True)
    plan = folder / "plan.json"
    if plan.exists():
        q = read(plan)
        assert q["source"] == digest(Path(__file__)) and q["code"] == digest(folder / "library.npz")
        return
    m = Compatible(root)
    rows = []
    view = []
    gap = []
    for j, seed in enumerate(m.ids):
        other, geo, _, _ = candidates(m.z[j], m.z)
        byshape = np.linalg.norm((m.shape - m.shape[j]) / m.scale, axis=1).argsort()
        ref = next(int(k) for k in other if k != j)
        alternatives = [int(k) for k in np.r_[geo[:9], byshape[:9]] if k not in (j, ref)]
        choice = int(np.random.default_rng(3312 + seed).choice(alternatives))
        for i in [ref, choice]:
            rows.append([seed, m.ids[i]])
        index, side = clock(m.actions[j])
        gap.append(int(anchors(m.actions[j])[1]) - index * 100)
        with np.load(root / f"replay/{seed}.npz") as f:
            assert int(f["idx"][index]) == 100 * index
            view.append(f["wrist"][index, side])
    assert len(rows) == 2 * len(m.ids) and len(set(map(tuple, rows))) == len(rows)
    np.savez_compressed(
        folder / "library.npz",
        ids=np.array(m.ids),
        shape=m.shape,
        z=m.z,
        q=m.q,
        views=np.stack(view),
        gap=np.array(gap),
        bg=m.bg,
    )
    spec = dict(
        source=digest(Path(__file__)),
        layout=digest(root / "layout.json"),
        templates=m.checks,
        rows=rows,
        code=digest(folder / "library.npz"),
        deps={
            k: digest(Path(__file__).with_name(f"omni_v12_piper_{k}.py"))
            for k in ("rich", "consistent", "replay", "phase")
        },
    )
    save(plan, spec)
    print("alternate pairs", len(rows), flush=True)


def collect(task, root, j):
    folder = root / "wrists"
    lock = folder / "plan.json"
    plan = read(lock)
    fingerprint = digest(lock)
    assert plan["source"] == digest(Path(__file__)) and plan["layout"] == digest(root / "layout.json")
    dest = folder / "views"
    dest.mkdir(exist_ok=True)
    env, limit = build(task, read(root / "layout.json"))
    tic = time.monotonic()
    try:
        for num, (seed, ref) in enumerate(plan["rows"][j::14]):
            path = dest / f"{seed}_{ref}.npz"
            note = path.with_suffix(".json")
            if note.exists():
                assert read(note)["archive"] == digest(path) and read(note)["plan"] == fingerprint
                continue
            f = root / f"replay/{ref}.npz"
            assert digest(f) == plan["templates"][str(ref)]
            with np.load(f) as demo:
                a = demo["actions"]
            index, side = clock(a)
            obs = env.reset("research", seed)
            initial = key(obs.cameras["front"].rgb)
            end = index * 100
            assert end < limit and end < len(a)
            for t in range(end):
                obs, done = env.step(step(a[t], False))
                if done:
                    break
            image = obs.cameras[("left_wrist", "right_wrist")[side]].rgb[::4, ::4]
            np.savez_compressed(path, view=image)
            save(
                note,
                dict(
                    seed=seed,
                    ref=ref,
                    plan=fingerprint,
                    steps=t + 1,
                    target=end,
                    input=initial,
                    archive=digest(path),
                    ended=bool(done),
                ),
            )
            if num % 10 == 0:
                print("wrist", j, num + 1, seed, ref, int(done), round(time.monotonic() - tic, 1), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--worker", type=int, choices=range(14))
    a = p.parse_args()
    if a.worker is None:
        prepare(a.root)
    else:
        collect(a.task, a.root, a.worker)
