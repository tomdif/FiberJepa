"""Probe the image-action frame, stage behind the inferred closing point and push.

All pose/contact measurements below the policy boundary are evaluator telemetry.
No measured poses, goals, rewards, contacts or simulator calls reach the policy.
This experiment explicitly assumes planar control transformations, knows which
commands set height and grip and uses a staged pusher controller.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import mlp
from .omni_v12_reach import load_model


def estimate_rotation(commands, observations):
    # Constrained least squares on row vectors, SO(2), resistant to one
    # direction being clipped by workspace limits. Identity if no evidence.
    c = np.asarray(commands).T @ np.asarray(observations)
    a, b = c[0, 0] + c[1, 1], c[0, 1] - c[1, 0]
    r = np.hypot(a, b)
    if r < 1e-5:
        return np.eye(2)
    return np.array([[a, b], [-b, a]]) / r


def changed_support(start, goal):
    """Reward agreement only where the two parked-arm views disagree.

    A complete switch scores one, no switch scores zero. A new occluder
    cannot raise the score above one or dominate remote parts of the image.
    """
    gap = np.linalg.norm(start.astype(np.float32) - goal.astype(np.float32), axis=-1)

    def recovered(now):
        err = np.linalg.norm(now.astype(np.float32) - goal.astype(np.float32), axis=-1)
        return float((gap * np.maximum(0.0, gap - err)).sum() / max(1e-6, float((gap * gap).sum())))

    return recovered


class ClosingPoint:
    def __init__(self, encoder, approach, motion, variant="stage", offset=2.7, extension=0.0):
        self.encoder, self.reach, self.motion = encoder, approach, motion
        self.offset = offset
        self.extension = extension
        self.variant = variant

    def encode(self, im):
        import cv2

        x = cv2.resize(im, (112, 112), interpolation=cv2.INTER_AREA)
        z = self.encoder(torch.from_numpy(x)[None])
        return z[0], self.reach(z)[0].numpy()

    @torch.inference_mode()
    def reset(self, im, goal):
        z, now = self.encode(im)
        _, end = self.encode(goal)
        delta = (end - now)[:2]
        self.direction = delta / max(np.linalg.norm(delta), 1e-6)
        self.length = np.linalg.norm(delta)
        self.test = np.repeat(np.array([[0.7, 0], [-0.7, 0], [0, 0.7], [0, -0.7]]), 2, axis=0)
        self.i = 0
        self.progress = changed_support(im, goal)
        self.z0 = z
        self.zref = z
        self.basis = []
        self.rot = np.eye(2)
        self.mode = "calibrate"
        self.trace = []
        self.meta = dict(initial=now.tolist(), goal=end.tolist())
        self.phase_t = 0

    @torch.inference_mode()
    def decide(self, rgb):
        z, r = self.encode(rgb)
        t = self.i
        progress = self.progress(rgb) if self.variant == "brake" else None
        if t and t <= 8 and t % 2 == 0:
            self.basis.append(((z - self.zref) @ self.motion).numpy()[:2])
            self.zref = z
        if t == 8:
            if self.variant != "identity":
                self.rot = estimate_rotation(self.test[::2], np.stack(self.basis))
            self.meta.update(map=self.rot.tolist(), response=np.stack(self.basis).tolist())
            self.mode = "align"
        if t < 8:
            u = np.array([*self.test[t], 0.0, 0.0, -0.10])
        else:
            direction = self.direction
            behind = 0 if self.variant == "center" else self.offset
            xy = r[:2] - direction * behind
            reach = np.linalg.norm(xy)
            if self.mode == "align" and (reach < 0.45 or t >= 20):
                self.mode = "lower"
                self.phase_t = t
            if self.mode == "lower" and ((t - self.phase_t >= 4 and r[2] > -0.5) or t >= 32):
                self.mode = "push"
                self.phase_t = t
                self.origin = z
            if self.mode == "align":
                move = 0.53 * xy
                vertical = np.clip(0.36 * (r[2] + 4.0), -0.90, 0.35)
            elif self.mode == "lower":
                move = 0.34 * xy
                vertical = np.clip(0.50 * r[2] - 0.18, -0.94, 0.0)
            else:
                diff = ((z - self.origin) @ self.motion).numpy()[:2]
                gap = (self.length + behind - 1.05 + self.extension) * direction - diff
                move = 0.35 * gap
                move *= min(1.0, 0.75 / max(np.linalg.norm(move), 1e-6))
                vertical = -0.12
            if self.variant == "brake":
                if self.mode == "push" and progress > 0.60:
                    self.mode = "release"
                    self.phase_t = t
                if self.mode == "release":
                    # Cut the push and break contact. All 48 commands still run.
                    move = np.zeros(2)
                    vertical = 0.55 if t - self.phase_t < 5 else 0.0
            u = np.array([*(move @ self.rot.T), vertical, 0.0, 0.55])
        u = np.clip(u, -1, 1).astype(np.float32)
        if not np.isfinite(u).all():
            raise ValueError("Nonfinite command")
        self.trace.append(dict(r=r.tolist(), u=u.tolist(), phase=self.mode, progress=progress))
        self.i += 1
        return u


def run(a):
    import cv2

    from . import omni_v8_autonomous_physics as v8
    from .omni_v10_cube_rgb_approach_test import DEFAULT_30_SEEDS
    from .omni_v12_evaluate import VisualAgent

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    from . import omni_v12_fixed_snapshot as snapshot

    model, _ = load_model(a.model, "cpu")
    ck = torch.load(a.approach, weights_only=True, map_location="cpu")
    if ck["meta"]["model_sha"] != file_digest(a.model):
        raise RuntimeError("Wrong readout")
    head = mlp(256, 3, 512)
    head.load_state_dict(ck["network"])
    actor = ClosingPoint(model.encoder, head.eval(), ck["motion"], a.variant, a.offset, a.extension)
    direct = VisualAgent(model, "cpu")
    env = v8.UnfamiliarPhysicsEnv(next(w for w in v8.UNFAMILIAR_WORLDS if w.name == "cube_ice_rot90"))
    seeds = DEFAULT_30_SEEDS[: a.count] if a.split == "dev" else list(range(4100000, 4100100))
    a.out.mkdir(exist_ok=True, parents=True)
    args = dict(
        model=file_digest(a.model),
        head=file_digest(a.approach),
        variant=a.variant,
        offset=a.offset,
        extension=a.extension,
        seeds=seeds,
        split=a.split,
        budget=48,
        source=file_digest(Path(__file__)),
        environment=file_digest(Path(v8.__file__)),
        snapshot=file_digest(Path(snapshot.__file__)),
    )
    if (a.out / "plan.json").exists() and json.loads((a.out / "plan.json").read_text()) != args:
        raise RuntimeError("Changed protocol")
    save_json(a.out / "plan.json", args)
    prior = []
    try:
        for seed in seeds:
            f = a.out / f"trial_{seed}.json"
            np.random.seed(seed)
            env.u.np_random = np.random.default_rng(seed)
            im, goal, _ = env.reset_task(seed=seed)
            im, goal, identity, restored = snapshot.restore(env, a.snapshots / a.split, seed, im, goal)
            if f.exists():
                row = json.loads(f.read_text())
                if identity != row["identity"]:
                    raise ValueError("Different initial state")
                prior.append(row)
                continue
            if a.variant == "direct":
                direct.reset(goal)
                pending = []
            else:
                actor.reset(im, goal)
            data = env.u.data
            m = env.u.model
            cube_id = m.body("object_0").id
            arm_ids = {i for i in range(m.nbody) if m.body(i).name.startswith("ur5e/")}

            def object_xyz():
                return data.joint("object_joint_0").qpos[:3].copy()

            def pinch():
                return data.site("ur5e/robotiq/pinch").xpos.copy()

            start = object_xyz()
            assert np.linalg.norm(start - env._goal_ref) >= 0.075
            info = dict(initial=start.tolist(), goal=env._goal_ref.tolist(), wrist=pinch().tolist())
            telemetry = []
            actions = []
            hold = best = 0
            for t in range(48):
                if a.variant == "direct":
                    if not pending:
                        pending = list(direct.decide(im))
                    u = pending.pop(0)
                else:
                    u = actor.decide(im)
                im, ok, dist = env.step_policy_action(u)
                actions.append(u.tolist())
                hold = hold + 1 if dist <= 0.04 else 0
                best = max(best, hold)
                touched = any(
                    (m.geom_bodyid[c.geom1] == cube_id and m.geom_bodyid[c.geom2] in arm_ids)
                    or (m.geom_bodyid[c.geom2] == cube_id and m.geom_bodyid[c.geom1] in arm_ids)
                    for c in data.contact
                )
                telemetry.append(
                    dict(
                        cube=object_xyz().tolist(),
                        pinch=pinch().tolist(),
                        touch=touched,
                        dist=float(dist),
                        shift=float(np.linalg.norm(object_xyz()[:2] - start[:2])),
                    )
                )
            row = dict(
                seed=seed,
                identity=identity,
                restored=restored,
                positions=info,
                evaluator=telemetry,
                actions=actions,
                visual=None if a.variant == "direct" else dict(meta=actor.meta, trace=actor.trace),
                touch=any(k["touch"] for k in telemetry),
                moved=max(k["shift"] for k in telemetry) >= 0.005,
                hold=best,
                hit=best > 0,
                hold4=best >= 4,
                final=telemetry[-1]["dist"] <= 0.04,
                best=min(k["dist"] for k in telemetry),
            )
            save_json(f, row)
            prior.append(row)
            if len(prior) == 1 or len(prior) % 5 == 0:
                print(a.variant, len(prior), totals(prior), flush=True)
    finally:
        env.close()
    save_json(
        a.out / "summary.json",
        dict(plan=file_digest(a.out / "plan.json"), n=len(prior), scores=totals(prior)),
    )


def totals(rows):
    return {k: sum(int(row[k]) for row in rows) for k in ("touch", "moved", "hit", "hold4", "final")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    base = Path("results/multimodal/omni_v12/cube")
    p.add_argument("--model", type=Path, default=base / "coherence_s0/model_5000.pt")
    p.add_argument("--approach", type=Path, default=base / "closure_s0/approach.pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--snapshots", type=Path, default=Path("results/multimodal/omni_v12/fixed_paired/resets"))
    p.add_argument("--variant", choices=["direct", "stage", "center", "identity", "brake"], default="stage")
    p.add_argument("--extension", type=float, default=0.0)
    p.add_argument("--offset", type=float, default=2.7)
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--split", choices=["dev", "confirm"], default="dev")
    run(p.parse_args())
