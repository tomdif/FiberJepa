"""Evaluate the extra-data impact model on earlier contact development starts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_impact_dynamics as net
from .omni_v12_cache import file_digest, save_json
from .omni_v12_contact_impulse import Impulse as Probe
from .omni_v12_cycle import read
from .omni_v12_fixed import estimate_rotation
from .omni_v12_fixed_snapshot import hash_arrays
from .omni_v12_impact_replay import DATA, measure


def weights():
    root = DATA.parent / "impact_s0"
    path = root / "weights.pt"
    assert file_digest(path) == read(root / "done.json")["sha"]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["spec"]["code"] == file_digest(Path(net.__file__))
    m = net.Dynamics()
    m.load_state_dict(ck["state"])
    return m.eval()


class Impulse(Probe):
    def __init__(self, method, model):
        super().__init__(method)
        self.model = model

    def start(self, im, goal):
        super().start(im, goal)
        self.goal = measure(goal, self.features) if self.features is not None else None
        self.states = []
        self.commands = []
        self.times = 0

    @torch.inference_mode()
    def act(self, im):
        if self.goal is None:
            return np.zeros(2, np.float32)
        k = self.times
        self.times += 1
        x = measure(im, self.features)
        if x is None:
            if not self.states:
                return np.zeros(2, np.float32)
            x = self.states[-1]
        self.states.append(x)
        if k == 2:
            self.rot = estimate_rotation(np.array([[1.0, 0.0]]), np.array([x[:2] - self.states[0][:2]]))
        if k < 4:
            return self.plan[k].copy()
        if k == 4:
            # Recenter the learned dynamics after calibration so that the
            # initial contact axis is defined just before the push.
            self.states = [x]
        states = torch.tensor(np.stack(self.states + [self.goal]))[None]
        history = torch.tensor(np.float32(self.commands + [np.zeros(2)]))[None]
        z, u, R = net.frame(states, history)
        now = z[:, -2]
        goal = z[:, -1]
        g = net.desired(now, goal)
        h = self.model.core(net.observation(z, u, torch.tensor([len(self.commands)])))
        inv = self.model.inverse(torch.cat([h, g], 1)).view(1, 4, 2).clamp(-1, 1)
        if self.method == "inverse":
            choice = inv[0, 0]
        else:
            # Vary the release point, force and lateral angle. The future
            # includes the residual slide after the candidate action stops.
            table = torch.cartesian_prod(
                torch.tensor([0.35, 0.65, 0.90]),
                torch.tensor([-0.40, -0.20, 0.0, 0.20, 0.40]),
                torch.tensor([1.0, 2.0, 4.0, 6.0, 8.0]),
            )
            pulses = torch.zeros(len(table), 8, 2)
            pulses[:] = torch.stack([table[:, 0], table[:, 1]], 1)[:, None]
            pulses *= torch.arange(8)[None, :, None] < table[:, 2, None, None]
            pulses = torch.cat([torch.zeros(1, 8, 2), torch.cat([inv, torch.zeros_like(inv)], 1), pulses], 0)
            pred = self.model.future(torch.cat([h.expand(len(pulses), -1), pulses.flatten(1)], 1)).view(
                -1, 4, 12
            )
            desired = goal - now
            j = min(3, max(0, (20 - k - 1) // 2))
            error = (45 * pred[:, j, 2:4] - desired[:, 2:4]).norm(dim=1)
            angle = (pred[:, j, 4:] - desired[:, 4:]).norm(dim=1)
            velocity = (pred[:, j, 2:4] - pred[:, max(0, j - 1), 2:4]).norm(dim=1)
            cost = error + 9 * angle + 10 * velocity + 0.7 * pulses.square().sum((1, 2))
            choice = pulses[cost.argmin(), 0]
            if self.method == "hybrid" and k < 7:
                choice = 0.7 * inv[0, 0] + 0.3 * choice
            if self.method == "release":
                choice = inv[0, 0] if cost[0] > cost.min() + 2 else torch.zeros(2)
        direction = (choice @ R[0].T).numpy().clip(-1.0, 1.0)
        v = np.clip(direction @ self.rot.T, -1, 1).astype(np.float32)
        self.commands.append((v @ self.rot).astype(np.float32))
        return v


def run(a):
    import cv2

    from . import omni_v10_pusht_screened_contact_test as screen

    cv2.setNumThreads(1)
    root = Path("results/multimodal/omni_v12/contact/directional_dev")
    a.out.mkdir(exist_ok=True, parents=True)
    methods = ("inverse", "forecast", "release", "hybrid")
    torch.set_num_threads(1)
    model = weights()
    spec = dict(
        source=file_digest(Path(__file__)),
        screen=file_digest(Path(screen.__file__)),
        baseline=file_digest(root / "plan.json"),
        methods=list(methods),
        weights=file_digest(DATA.parent / "impact_s0/weights.pt"),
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
                    actor = Impulse(mode, model)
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
    p.add_argument("--out", type=Path, default=Path("results/multimodal/omni_v12/contact/impact_dev"))
    run(p.parse_args())
