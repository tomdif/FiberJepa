"""Screen passive occlusion by conservation of painted area. Infer a possible
contact pivot from the broadest interior of the moving silhouette. Development
control, using only observed RGB and an explicit disk and planar-motion prior.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_contact_impulse import Impulse as Original
from .omni_v12_contact_impulse import locate, pack, unit, vector
from .omni_v12_fixed import estimate_rotation
from .omni_v12_fixed_snapshot import hash_arrays


def regions(start, goal):
    x, y = pack(start), pack(goal)
    keys, counts = np.unique(x[x != y], return_counts=True)
    records = []
    for key, n in zip(keys, counts, strict=True):
        if n < 15:
            continue
        a = x == key
        b = y == key
        area, final = a.sum(), b.sum()
        if min(area, final) < 18 or area > x.size * 0.2:
            continue
        p = locate(x, key)
        q = locate(y, key)
        if p is None or q is None:
            continue
        overlap = (a & b).sum()
        transport = min(area, final) - overlap
        if transport < 0.22 * min(area, final):
            continue
        # A newly revealed part of a stationary painted goal contributes
        # little mass transported out of the original region.
        score = transport * (min(area, final) / max(area, final)) ** 1.5
        yy, xx = np.nonzero(a)
        rad = np.mean((xx - p[0]) ** 2 + (yy - p[1]) ** 2)
        compact = area / (2 * np.pi * rad)
        records.append(((score, int(key), unit(vector(key)), p, q, area), compact))
    if len(records) < 2:
        return None
    passive = max(records, key=lambda r: r[0][0])[0]
    other = [r for r in records if r[0][5] < passive[5] * 0.48]
    if not other:
        return None
    disk = max(other, key=lambda r: r[1] ** 3 * r[0][0])[0]
    return [disk, passive]


def core(im, entry):
    v = vector(entry[1])
    mask = np.linalg.norm(im.astype(float) - v, axis=-1) < 28
    thick = cv2.distanceTransform(
        cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8), anchor=(1, 1)),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )
    weight = np.maximum(thick - 0.91 * thick.max(), 0)
    yy, xx = np.indices(weight.shape)
    return np.array([(xx * weight).sum(), (yy * weight).sum()]) / max(weight.sum(), 1) + 1.0


class Pivot(Original):
    def start(self, im, goal):
        super().start(im, goal)
        self.features = regions(im, goal)
        if self.features is None:
            return
        self.agent, self.world = self.features
        self.origin = self.agent[3]
        self.old = self.first = self.world[3]
        self.g = self.world[4]
        self.velocity = np.zeros(2)
        self.last = self.origin
        self.travel = np.linalg.norm(self.g - self.first)
        self.pivot = core(im, self.world)
        self.start_axis = unit(self.first - self.origin)
        self.ray = unit(self.pivot - self.origin)
        if self.method != "mass":
            self.start_axis = self.ray
        self.heading = self.start_axis
        self.limit = 10
        self.amplitude = 0.9
        if self.method == "slow":
            self.amplitude = np.clip(self.travel / 100, 0.42, 0.9)
        if self.method == "timed":
            self.limit = round(np.clip((self.travel + 18) / 14, 2, 10))
        if self.method == "two":
            self.plan = np.array([[0.34, 0], [-0.34, 0]], dtype=np.float32)

    def act(self, im):
        k = self.i
        self.i += 1
        if self.features is None:
            return np.zeros(2, np.float32)
        x = pack(im)
        a = locate(x, self.agent[1])
        o = locate(x, self.world[1])
        if a is None:
            a = self.last
        if o is None:
            o = self.old
        if k == (1 if self.method == "two" else 2):
            self.rot = estimate_rotation(np.array([[1.0, 0.0]]), np.array([a - self.origin]))
        self.last = a
        self.velocity = 0.6 * (o - self.old) + 0.4 * self.velocity
        self.old = o
        if k < len(self.plan):
            return self.plan[k].copy()
        dist = np.linalg.norm(self.g - o)
        if self.method in ["mass", "pivot", "two"]:
            if dist < 5:
                self.end = True
            speed = np.clip((dist - 0.6 * max(0.0, self.velocity @ unit(self.g - o))) / 24, 0, 1)
        else:
            speed = self.amplitude
            if k >= len(self.plan) + self.limit:
                self.end = True
        v = self.heading * speed
        if self.end:
            v = np.zeros(2)
        return np.clip(v @ self.rot.T, -1.0, 1.0).astype(np.float32)


def run(a):
    import cv2

    from . import omni_v10_pusht_screened_contact_test as screen

    cv2.setNumThreads(1)
    root = Path("results/multimodal/omni_v12/contact/directional_dev")
    a.out.mkdir(exist_ok=True, parents=True)
    methods = ("mass", "pivot", "two", "full", "slow", "timed")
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
                    actor = Pivot(mode)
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
    p.add_argument("--out", type=Path, default=Path("results/multimodal/omni_v12/contact/core_dev"))
    run(p.parse_args())
