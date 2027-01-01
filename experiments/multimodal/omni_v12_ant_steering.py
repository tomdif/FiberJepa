"""Paired test of trained rhythmic action effects from RGB with matched integration and starting images."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import omni_v10_antmaze_local_gait_test as local
from . import omni_v12_ant_rhythm as rhythm
from .omni_v12_cache import file_digest, save_json


class Servo:
    """Preserve phase while on course. Change gaits only on visual evidence.
    Corrections are estimated in the color plane, not physical coordinates.
    """

    def __init__(self, eye, bank, means, spread, mode):
        self.eye, self.bank, self.means, self.spread, self.mode = eye, bank, means, spread, mode
        self.t = 0
        self.which = None
        self.heading = np.eye(2)
        self.history = []
        self.choices = []
        self.begin = 0

    def decide(self, image, goal):
        position = self.eye(image)
        self.history.append(position)
        delta = goal - position
        dist = np.linalg.norm(delta)
        age = self.t - self.begin
        if not self.t or (age >= 8 and self.t % 4 == 0):
            if self.t:
                recent = (self.history[-1] + self.history[-2] - self.history[-8] - self.history[-7]) * 0.5
                # Estimate a slow rotation error using displacement from the
                # start of the gait. Ignore stalls and small movements.
                if self.mode == "heading" and age % 8 == 0 and age <= 48:
                    nominal = self.means[self.which, age // 8 - 1]
                    seen = position - self.history[self.begin]
                    if min(np.linalg.norm(nominal), np.linalg.norm(seen)) > 6:
                        from .omni_v12_fixed import estimate_rotation

                        ang = estimate_rotation(nominal[None], seen[None])
                        self.heading = estimate_rotation(np.eye(2), 0.45 * self.heading + 0.55 * ang)
            else:
                recent = np.zeros(2)
            intensity = np.linalg.norm(recent)
            desired = delta @ self.heading.T
            # Aim at a point short of the center to allow for inertia.
            adjusted = desired - 0.42 * (recent @ self.heading.T)
            horizon = np.array([8, 16, 24, 32, 40, 48])
            trial = np.linalg.norm(adjusted - self.means, axis=-1) + 0.32 * self.spread
            trial += 0.045 * horizon
            trial += np.maximum(0, horizon - (100 - self.t)) * 0.12
            if self.mode == "early":
                along = (self.means @ desired) / max(dist, 1.0)
                side = np.abs(self.means @ np.array([-desired[1], desired[0]])) / max(dist, 1.0)
                trial = abs(along - dist) + 1.6 * side + 0.42 * self.spread + 0.025 * horizon
            if self.which is not None:
                trial[self.which] -= 0.8
            k, span = np.unravel_index(np.argmin(trial), trial.shape)
            if not self.t and self.mode != "early":
                k = rhythm.select(delta, self.means, self.spread, 48)
                span = 5
            # Switching breaks the contact sequence with the ground. Hold
            # through a stride when already approaching the visual endpoint.
            approach = float(delta @ recent) / (max(1.0, dist) * max(1.0, intensity))
            keep = self.which is not None and (
                age < 16 and self.mode != "early" or (approach > 0.68 and intensity > 0.8 and dist > 3.5)
            )
            if not keep and self.which != k:
                self.which = int(k)
                self.begin = self.t
            self.choices.append(
                dict(
                    t=self.t,
                    index=self.which,
                    delta=delta.tolist(),
                    keep=bool(keep),
                    motion=recent.tolist(),
                    rot=self.heading.tolist(),
                )
            )
        u = self.bank[self.which, (self.t - self.begin) % self.bank.shape[1]]
        self.t += 1
        return u


def evaluate(env, a, eye, bank, means, spread):
    rows = []
    for task in range(1, 6):
        spec = env.unwrapped.task_infos[task - 1]
        nxt = local.shortest_next_cells(
            env.unwrapped.maze_map, tuple(spec["init_ij"]), tuple(spec["goal_ij"])
        )
        for rep in range(4):
            seed = 96000 + task * 100 + rep
            goal, center = local.render_adjacent_cell_goal_rgb(env, task, seed, nxt[0])
            obs, _, st = local.paired_reset(env, task, seed)

            import mujoco as mj

            model, state = env.unwrapped.model, env.unwrapped.data
            kind = mj.mjtState.mjSTATE_INTEGRATION
            exact = np.empty(mj.mj_stateSize(model, kind))
            mj.mj_getState(model, state, exact, kind)
            obs = obs.copy()

            def sha(x):
                return hashlib.sha256(x.tobytes()).hexdigest()

            g = eye(goal)
            data = {}
            for mode in ["preserve", "heading", "early"]:
                now, _, s = local.paired_reset(env, task, seed)
                render_error = np.abs(now.astype("int16") - obs)
                if not np.array_equal(st, s) or render_error.max() > 1 or render_error.mean() > 0.01:
                    raise ValueError("unpaired")
                mj.mj_setState(model, state, exact, kind)
                mj.mj_forward(model, state)
                mj.mj_setState(model, state, exact, kind)
                check = np.empty_like(exact)
                mj.mj_getState(model, state, check, kind)
                if not np.array_equal(check, exact):
                    raise ValueError("imprecise restore")
                now = obs.copy()
                actor = Servo(eye, bank, means, spread, mode)
                series = []
                chosen = actor.choices
                for t in range(100):
                    now, _, term, trunc, info = env.step(actor.decide(now, g))
                    xy = np.asarray(info["xy"])
                    series.append(
                        dict(
                            distance=float(np.linalg.norm(xy - center)),
                            entered=bool(env.unwrapped.xy_to_ij(xy) in nxt),
                        )
                    )
                    if term or trunc:
                        break
                data[mode] = dict(
                    physics=sha(check),
                    render_error=float(render_error.mean()),
                    choices=chosen,
                    metrics=series,
                    crossed=any(x["entered"] for x in series),
                    center=min(x["distance"] for x in series) <= float(env.unwrapped._goal_tol),
                )
            rows.append(dict(task=task, seed=seed, images=sha(obs) + sha(goal), runs=data))
            save_json(a.out / "dev.json", rows)
            if len(rows) % 4 == 0:
                print(
                    "dev",
                    len(rows),
                    {k: [sum(x["runs"][k][m] for x in rows) for m in ("crossed", "center")] for k in data},
                    flush=True,
                )


def run(a):
    import ogbench

    a.out.mkdir(exist_ok=True, parents=True)
    spec = json.loads((a.base / "plan.json").read_text())
    assert spec["source"] == file_digest(Path(rhythm.__file__))
    bank = rhythm.actions(spec["seed"], spec["size"], 100)
    assert hashlib.sha256(bank.tobytes()).hexdigest() == spec["bank_hash"]
    eye = rhythm.Vision(spec["encoder"])
    files = sorted((a.base / "replay").glob("gait_*.json"))
    assert len(files) == spec["size"]
    rows = [json.loads(p.read_text()) for p in files]
    assert [row["gait"] for row in rows] == list(range(len(files)))
    means, spread = rhythm.fit(rows)
    settings = dict(source=file_digest(Path(__file__)), training=spec, data=[file_digest(p) for p in files])
    lock = a.out / "plan.json"
    if lock.exists() and json.loads(lock.read_text()) != settings:
        raise ValueError("protocol changed")
    save_json(lock, settings)
    env = ogbench.make_env_and_datasets(local.ENV_NAME, env_only=True)
    try:
        evaluate(env, a, eye, bank, means, spread)
    finally:
        for name, x in tuple(vars(env.unwrapped).items()):
            if type(x).__name__ == "Renderer" and hasattr(x, "close"):
                x.close()
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    r = Path("results/multimodal/omni_v12/ant")
    p.add_argument("--out", type=Path, default=r / "steering_dev")
    p.add_argument("--base", type=Path, default=r / "rhythm_dev")
    run(p.parse_args())
