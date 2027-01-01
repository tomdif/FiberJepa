"""Compare controls that explicitly budget for residual momentum on development cases."""

import argparse
import json
from pathlib import Path

import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_contact_impulse import Impulse as Probe
from .omni_v12_contact_impulse import locate, pack, unit
from .omni_v12_fixed import estimate_rotation
from .omni_v12_fixed_snapshot import hash_arrays


class Impulse(Probe):
    def act(self, im):
        k = self.i
        self.i += 1
        if self.features is None or self.end:
            return np.zeros(2, np.float32)
        x = pack(im)
        a = locate(x, self.agent[1])
        o = locate(x, self.world[1])
        if a is None:
            a = self.last
        if o is None:
            o = self.old
        if k == 2:
            self.rot = estimate_rotation(np.array([[1.0, 0.0]]), np.array([a - self.origin]))
        self.velocity = 0.7 * (o - self.old) + 0.3 * self.velocity
        self.old = o
        self.last = a
        if k < 4:
            return self.plan[k].copy()
        kind, duration = self.method.split("_")
        steps = float(duration)
        side = self.start_axis
        delta = self.g - o
        direction = unit(self.g - self.first)
        if kind == "mix":
            side = unit(0.72 * side + 0.28 * direction)
        if kind == "contact":
            side = unit(0.82 * side + 0.18 * unit(o - a))
        # Command magnitude is proportional to travel divided by the
        # effective remaining coast time. Release when projected drift
        # already reaches the target or lateral error dominates.
        dist = np.linalg.norm(delta)
        speed = max(0.0, unit(delta) @ self.velocity)
        release = dist <= max(7, min(steps, 20 - k) * speed) or direction @ delta < 0.0
        if kind == "soft":
            u = min(0.96, max(0.25, self.travel / 108))
        elif kind == "ramp":
            u = 0.94 if k < 6 else np.clip(self.travel / 120.0, 0.42, 0.89)
        elif kind == "fixed":
            u = 0.90 if k - 4 < int(steps) else 0.0
            release = False
        else:
            u = 0.90
        if release or k >= 14:
            u = 0.0
            self.end = True
        return np.clip(u * side @ self.rot.T, -1, 1).astype(np.float32)


def run(a):
    import cv2

    from . import omni_v10_pusht_screened_contact_test as screen

    cv2.setNumThreads(1)
    root = Path("results/multimodal/omni_v12/contact/directional_dev")
    a.out.mkdir(exist_ok=True, parents=True)
    methods = ("fixed_3", "fixed_5", "fixed_7", "hard_4", "hard_9", "mix_7", "contact_8", "soft_6", "ramp_5")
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
    p.add_argument("--out", type=Path, default=Path("results/multimodal/omni_v12/contact/coast_dev"))
    run(p.parse_args())
