"""Evaluation-only rendering test for angle aliasing in screened PushT.
Counterfactual static poses do not enter any policy or training file.
"""

from pathlib import Path

import numpy as np

from . import omni_v10_pusht_screened_contact_test as screen
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read
from .omni_v12_fixed_snapshot import hash_arrays
from .omni_v12_inertia_views import View
from .omni_v12_momentum import rotation_target


def draw(env, state):
    # The public _set_state advances the simulation one timestep. Setting
    # just the renderable transforms leaves the prescribed position intact.
    env.u.agent.position = tuple(state[:2])
    env.u.block.angle = float(state[4])
    env.u.block.position = tuple(state[2:4])
    env.u.space.reindex_shapes_for_body(env.u.agent)
    env.u.space.reindex_shapes_for_body(env.u.block)
    env.u._set_goal_state(state.copy())
    return env.render_rgb().copy()


def test():
    folder = ROOT / "inertia/dev/render_alias"
    folder.mkdir(parents=True, exist_ok=True)
    for j, (name, factory) in enumerate(screen.make_five_contact_worlds()):
        path = ROOT / "contact/directional_dev" / name / "starts.json"
        env = factory()
        rows = []
        try:
            for seed in read(path)["accepted_seeds"]:
                x, g, _ = env.reset_task(seed=seed)
                s, t = env.u._get_obs().copy(), env._goal_ref.copy()
                view = View(x, g)
                if not view.ok:
                    continue
                angle, period = rotation_target(view, g)
                theta = t[4] - s[4]
                err = float(abs(np.angle(np.exp(1j * (theta - angle)))))
                err2 = float(abs((theta - angle + period / 2) % period - period / 2))
                frames = []
                tests = []
                for k in range(4):
                    altered = t.copy()
                    altered[4] += np.pi * k / 2
                    y = draw(env, altered)
                    h = env.u._get_obs().copy()
                    assert np.linalg.norm(h[2:4] - t[2:4]) < 1e-5
                    frames.append(y)
                    delta = abs(y.astype(int) - frames[0])
                    tests.append(
                        dict(
                            different=int(np.any(delta, axis=2).sum()),
                            max=int(delta.max()),
                            key=hash_arrays(y),
                            score=screen.pusht_pose_err(h, t)[1],
                        )
                    )
                rows.append(
                    dict(
                        seed=seed,
                        true=float(theta),
                        estimate=angle,
                        period=period,
                        error=err,
                        reduced=err2,
                        original=int(np.any(frames[0] != g, axis=2).sum()),
                        tests=tests,
                    )
                )
        finally:
            env.close()
        target = folder / (name + ".json")
        report = dict(
            source=file_digest(Path(__file__)),
            cases=file_digest(path),
            screen=file_digest(Path(screen.__file__)),
            rows=rows,
        )
        if target.exists():
            assert read(target) == report
        else:
            save_json(target, report)
        print(
            name,
            len(rows),
            sum(r["original"] == 0 for r in rows),
            sum(r["error"] < 0.45 for r in rows),
            sum(r["reduced"] < 0.45 for r in rows),
            np.median([[q["different"] for q in r["tests"]] for r in rows], axis=0),
            flush=True,
        )


if __name__ == "__main__":
    test()
