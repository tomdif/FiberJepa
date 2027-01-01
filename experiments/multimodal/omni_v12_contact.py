"""One closed-loop rollout per screened start on each unfamiliar PushT world.

Controller only gets images and its previous commands. Estimate an orientation
in the control plane from four small motor pulses, counting them in the 20-step
budget. The motion decoder is fit once on the unmodified demonstration pool.
No access to the world's rotation, shape, reward or goal coordinates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import DirectJEPA
from .omni_v12_evaluate import VisualAgent
from .omni_v12_fixed import estimate_rotation
from .omni_v12_fixed_snapshot import hash_arrays


def movement(start, end):
    import cv2

    def down(img):
        return cv2.cvtColor(cv2.resize(img, (112, 112), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)

    flow = cv2.calcOpticalFlowFarneback(down(start), down(end), None, 0.5, 3, 13, 3, 5, 1.2, 0)
    velocity = flow.reshape(-1, 2)
    weight = (velocity**2).sum(1)
    return (weight[:, None] * velocity).sum(0) / max(float(weight.sum()), 1e-6)


class Align(VisualAgent):
    def __init__(self, model, meter, mode):
        super().__init__(model, "cpu", 3)
        self.mode = mode
        self.meter = meter
        self.pulses = np.array([[0.13, 0], [-0.13, 0], [0, 0.13], [0, -0.13]], np.float32)

    def start(self, start, goal):
        super().reset(goal)
        self.current = start
        self.index = 0
        self.motion = []
        self.matrix = np.eye(2, dtype=np.float32)
        self.plan = []

    @torch.inference_mode()
    def act(self, rgb):
        t = self.index
        self.index += 1
        if self.mode != "direct" and t <= 4:
            if t > 0:
                delta = (
                    movement(self.current, rgb)
                    if self.mode == "flow"
                    else ((self.encode(rgb) - self.encode(self.current)) @ self.meter)[0].numpy()
                )
                self.motion.append(delta)
            self.current = rgb.copy()
            if t < 4:
                return self.pulses[t].copy()
            if self.mode != "uncalibrated":
                self.matrix = estimate_rotation(self.pulses, self.motion).astype(np.float32)
            self.prev = self.pulses[-self.model.history :] @ self.matrix
        if not self.plan:
            z = self.encode(rgb)
            h = torch.from_numpy(self.prev)[None]
            forecast = self.model.commands(z, self.goal, h)[0].cpu().numpy()
            self.plan = list(forecast[: self.commit])
        issued = np.clip(self.plan.pop(0) @ self.matrix.T, -1, 1)
        if not np.isfinite(issued).all():
            raise RuntimeError("Nonfinite control")
        self.prev = np.concatenate([self.prev, (issued @ self.matrix)[None]])[-self.model.history :]
        return issued


def run(a):
    import cv2

    from . import omni_v10_pusht_screened_contact_test as screen

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = a.base / "model_5000.pt"
    ck = torch.load(model, map_location="cpu", weights_only=True)
    agent = DirectJEPA(**ck["cfg"])
    agent.load_state_dict(ck["state"])
    agent.eval()
    meter = torch.load(a.base / "calibration.pt", map_location="cpu", weights_only=True)
    if meter["meta"]["model_sha"] != file_digest(model):
        raise ValueError("Bad motor basis")
    modes = ("direct", "uncalibrated", "latent", "flow")
    policy = {k: Align(agent, meter["matrix"], k) for k in modes}
    folder = a.out
    folder.mkdir(exist_ok=True, parents=True)
    plan = dict(
        per_world=a.count,
        budget=20,
        methods=list(modes),
        source=file_digest(Path(__file__)),
        screen=file_digest(Path(screen.__file__)),
        model=file_digest(model),
        map=file_digest(a.base / "calibration.pt"),
        split=a.split,
        primary="last three steps within 28px and 0.45rad",
        secondary="any hit, peak motion",
    )
    if (folder / "plan.json").exists() and json.loads((folder / "plan.json").read_text()) != plan:
        raise RuntimeError("Protocol changed")
    save_json(folder / "plan.json", plan)
    results = {}
    for j, (world, factory) in enumerate(screen.make_five_contact_worlds()):
        family = folder / world
        family.mkdir(exist_ok=True)
        env = factory()
        try:
            start = (240000 if a.split == "dev" else 6400000) + 2000 * j
            # The environment selection and zero-action stability checks see
            # simulator state. They execute before any scored policy.
            probe = screen.collect_screened_seeds(env, seed_start=start, n_keep=a.count)
            if probe["zero_action_wins"] or probe["zero_action_drift_gt5"]:
                raise RuntimeError("Unstable start")
            save_json(family / "starts.json", probe)
            rows = []
            for n, seed in enumerate(probe["accepted_seeds"]):
                f = family / f"task_{n:03}.json"
                if f.exists():
                    r = json.loads(f.read_text())
                    if r["seed"] != seed:
                        raise RuntimeError("Changed episode")
                    rows.append(r)
                    continue
                identity = None
                uses = {}
                for name in modes:
                    im, goal, _ = env.reset_task(seed=seed)
                    state = env.u._get_obs().copy()
                    code = hash_arrays(im, goal, state, env._goal_ref)
                    if identity is not None and code != identity:
                        raise ValueError("Paired start mismatch")
                    identity = code
                    actor = policy[name]
                    actor.start(im, goal)
                    trace = []
                    for t in range(20):
                        u = actor.act(im)
                        im, _, _ = env.step_policy_action(u)
                        now = env.u._get_obs()
                        dist, angle = screen.pusht_pose_err(now, env._goal_ref)
                        trace.append(
                            dict(
                                action=u.tolist(),
                                distance=float(dist),
                                angle=float(angle),
                                success=bool(dist < 28 and angle < 0.45),
                                moved=float(np.linalg.norm(now[2:4] - state[2:4])),
                            )
                        )
                    uses[name] = dict(
                        hold=all(x["success"] for x in trace[-3:]),
                        ever=any(x["success"] for x in trace),
                        moved=max(x["moved"] for x in trace) >= 5,
                        axis=actor.matrix.tolist(),
                        trace=trace,
                    )
                r = dict(seed=seed, initial=identity, metrics=uses)
                rows.append(r)
                save_json(f, r)
            result = {
                k: [sum(int(row["metrics"][k][name]) for row in rows) for name in ("hold", "ever", "moved")]
                for k in modes
            }
            results[world] = result
            print(world, "hold,ever,moved", result, flush=True)
            save_json(folder / "results.json", results)
        finally:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("results/multimodal/omni_v12/pusht/baseline_s0"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--split", choices=["dev", "confirm"], default="dev")
    run(p.parse_args())
