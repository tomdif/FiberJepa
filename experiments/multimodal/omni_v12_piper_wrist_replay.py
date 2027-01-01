"""Gather alternate wrist views on public training layouts in simulation.
Replay only the approach, ending at a fixed pre-grip time on the donor clock.
The sensor readout is the supervision. The simulation grade is never queried.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from . import omni_v12_piper_wrist as design
from .omni_v12_piper_phase import step
from .omni_v12_piper_retail import digest, key, read, save
from .omni_v12_piper_rich import build
from .omni_v12_piper_wrist import clock


def collect(task, root, j):
    folder = root / "wrists"
    lock = folder / "plan.json"
    plan = read(lock)
    fingerprint = digest(lock)
    assert plan["source"] == digest(Path(design.__file__)) and plan["layout"] == digest(root / "layout.json")
    amendment = dict(
        plan=fingerprint,
        collector=digest(Path(__file__)),
        factory=digest(Path(__file__).with_name("omni_v12_piper_rich.py")),
    )
    assert plan["deps"]["rich"] == amendment["factory"]
    runlock = folder / f"collector_{j}.json"
    if runlock.exists():
        assert read(runlock) == amendment
    else:
        save(runlock, amendment)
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
        raise ValueError("worker required")
    else:
        collect(a.task, a.root, a.worker)
