"""Visual impulse control on shifted PushT worlds. This diagnostic uses a
piecewise-constant appearance and translation prior, without object labels or
an offline detector. It is a geometric control to test alongside the JEPA.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_fixed import estimate_rotation
from .omni_v12_fixed_snapshot import hash_arrays


def pack(x):
    return x[:, :, 0].astype(np.int32) * 65536 + x[:, :, 1].astype(np.int32) * 256 + x[:, :, 2]


def vector(label):
    return np.array([label >> 16, (label >> 8) % 256, label % 256], float)


def unit(x):
    return x / max(np.linalg.norm(x), 1.0e-7)


def locate(im, code):
    row, col = np.nonzero(im == code)
    if not len(row):
        return None
    return np.array([col.mean(), row.mean()])


def appearance(start, goal):
    # Rank recurrent colors by how many pixels change. Suppress stationary
    # surfaces, border shades and duplicate tones on the same moving patch.
    im = pack(start)
    target = pack(goal)
    keys, counts = np.unique(im[im != target], return_counts=True)
    groups = []
    for label, num in zip(keys, counts):
        if num < 10:
            continue
        a = locate(im, label)
        b = locate(target, label)
        if b is None:
            continue
        distance = np.linalg.norm(b - a)
        appearance = unit(vector(label))
        amount = int(np.sum(im == label))
        if amount > im.size * 0.25 or distance < 2.0:
            continue
        score = min(amount, int(np.sum(target == label))) * min(distance, 10.0) * min(1.0, 3.0 * num / amount)
        groups.append((score, int(label), appearance, a, b, amount))
    kept = []
    for entry in sorted(groups, key=lambda x: -x[0]):
        if all(np.dot(entry[2], prev[2]) < 0.986 or np.linalg.norm(entry[3] - prev[3]) > 10 for prev in kept):
            kept.append(entry)
        if len(kept) == 2:
            break
    if len(kept) < 2:
        return None
    return sorted(kept, key=lambda x: x[-1])


class Impulse:
    def __init__(self, method):
        self.method = method

    def start(self, im, goal):
        self.features = appearance(im, goal)
        self.i = 0
        self.end = False
        self.rot = np.eye(2)
        self.plan = np.array([[0.18, 0], [0.18, 0], [-0.31, 0], [0, 0]], np.float32)
        if self.features is not None:
            self.agent, self.world = self.features
            self.old = self.world[3]
            self.g = self.world[4]
            self.origin = self.agent[3]
            self.first = self.world[3]
            self.travel = np.linalg.norm(self.g - self.first)
            self.velocity = np.zeros(2)
            self.last = self.origin
            self.start_axis = unit(self.first - self.origin)

    def act(self, im):
        k = self.i
        self.i += 1
        if self.features is None or self.end:
            return np.zeros(2, np.float32)
        packed = pack(im)
        selfpos = locate(packed, self.agent[1])
        obj = locate(packed, self.world[1])
        if obj is None:
            obj = self.old
        if selfpos is None:
            selfpos = self.last
        if k == 2:
            self.rot = estimate_rotation(np.array([[1.0, 0.0]]), np.array([selfpos - self.origin]))
        self.velocity = 0.68 * (obj - self.old) + 0.32 * self.velocity
        self.old = obj
        self.last = selfpos
        if k < 4:
            return self.plan[k].copy()
        delta = self.g - obj
        axis = unit(delta)
        radius = float(np.linalg.norm(delta))
        vel = self.velocity
        bearing = unit(obj - selfpos)
        # Accelerate the passive object, then release and observe coasting.
        inertia = max(float(axis @ vel), 0.0)
        if self.method == "fixed":
            v = 0.89 * self.start_axis if k < 12 else np.zeros(2)
        elif self.method == "aim":
            v = (
                0.90 * unit(0.45 * self.start_axis + 0.55 * unit(self.g - self.first))
                if k < 12
                else np.zeros(2)
            )
        else:
            free = 1.6 if self.method == "brake" else 0.6
            if self.method == "follow":
                free = 1.2
            side = bearing if self.method == "follow" else self.start_axis
            forward = max(0.0, float(side @ axis))
            angle_mix = 0.44 + 0.40 * forward
            aim = unit((1 - angle_mix) * side + angle_mix * axis)
            if self.method == "center":
                aim = side
            magnitude = np.clip((radius - free * inertia) / 24, 0.0, 1.0)
            v = magnitude * aim
            if radius < 5.0:
                self.end = True
                v = np.zeros(2)
        return np.clip(v @ self.rot.T, -1.0, 1.0).astype(np.float32)


def run(a):
    import cv2

    from . import omni_v10_pusht_screened_contact_test as screen

    cv2.setNumThreads(1)
    root = Path("results/multimodal/omni_v12/contact/directional_dev")
    a.out.mkdir(exist_ok=True, parents=True)
    methods = ("fixed", "aim", "center", "follow", "brake", "drive")
    spec = dict(
        source=file_digest(Path(__file__)),
        screen=file_digest(Path(screen.__file__)),
        baseline=file_digest(root / "plan.json"),
        methods=list(methods),
        budget=20,
    )
    lock = a.out / "plan.json"
    if lock.exists() and json.loads(lock.read_text()) != spec:
        raise ValueError("Different protocol")
    save_json(lock, spec)
    for name, factory in screen.make_five_contact_worlds():
        env = factory()
        folder = a.out / name
        folder.mkdir(exist_ok=True)
        rows = []
        try:
            for file in sorted((root / name).glob("task_*.json")):
                ref = json.loads(file.read_text())
                uses = {}
                for mode in methods:
                    im, goal, _ = env.reset_task(seed=ref["seed"])
                    state = env.u._get_obs().copy()
                    assert ref["initial"] == hash_arrays(im, goal, state, env._goal_ref)
                    actor = Impulse(mode)
                    actor.start(im, goal)
                    trace = []
                    for k in range(20):
                        u = actor.act(im)
                        im, _, _ = env.step_policy_action(u)
                        now = env.u._get_obs()
                        d, w = screen.pusht_pose_err(now, env._goal_ref)
                        trace.append(
                            dict(
                                u=u.tolist(),
                                distance=float(d),
                                angle=float(w),
                                success=bool(d < 28 and w < 0.45),
                                moved=float(np.linalg.norm(now[2:4] - state[2:4])),
                            )
                        )
                    uses[mode] = dict(
                        trace=trace,
                        hold=all(x["success"] for x in trace[-3:]),
                        ever=any(x["success"] for x in trace),
                        moved=max(x["moved"] for x in trace) >= 5,
                        matrix=actor.rot.tolist(),
                        supported=actor.features is not None,
                    )
                row = dict(seed=ref["seed"], initial=ref["initial"], metrics=uses)
                save_json(folder / file.name, row)
                rows.append(row)
            assert len(rows) == 20
            print(
                name,
                {
                    k: [
                        sum(int(r["metrics"][k][m]) for r in rows)
                        for m in ("hold", "ever", "moved", "supported")
                    ]
                    for k in methods
                },
                flush=True,
            )
        finally:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/multimodal/omni_v12/contact/impulse_dev"))
    run(p.parse_args())
