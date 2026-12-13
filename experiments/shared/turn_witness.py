"""Verify reachability and exact images, including with the released PushT reset path."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .arrangements import witness
from .transcript import check, emit, sha
from .turn_reference import SOURCE, selected
from .turn_return import FOLDER, Arcs


def verify(upstream):
    if upstream:
        from scripts.reference_h import planning_eval, repo

        check(
            Path(planning_eval.swm.__file__).resolve().parent == repo / "stable_worldmodel", "Fork"
        )
    import pymunk

    from fiber.evaluate import close_env, make_env

    env = make_env("pusht")
    data = {}
    try:
        for pilot in (True, False):
            name = "practice" if pilot else "independent"
            db = Arcs(name)
            ids = selected(pilot) if upstream else list(range(len(db.source)))
            mismatches = []
            for i in ids:
                r = db.source[i]
                start = np.array(r["initial"])
                goal = np.array(r["goal"])
                seed = r["seed"]
                path = np.array(r["path"])
                if upstream:
                    env.reset(seed=seed)
                    env._set_state(start.copy())
                    env._set_goal_state(goal.copy())
                    if not np.allclose(
                        env._get_obs(), start, atol=1e-8, rtol=0
                    ) or not np.array_equal(env.render(), db.frames_rgb[i, 0]):
                        mismatches.append(i)
                    env.reset(seed=seed, options=dict(state=start.copy(), goal_state=start.copy()))
                    env._set_goal_state(goal.copy())
                    check(np.allclose(env._get_obs(), start, atol=1e-8, rtol=0), "Start")
                    first = env.render().copy()
                    hit = 0
                    for j, a in enumerate(path, 1):
                        obs, _, ok, truncated, _ = env.step(a)
                        check(not truncated, "Time")
                        if ok and not hit:
                            hit = j
                    check(ok and np.allclose(obs["state"], goal, rtol=0, atol=1e-8), "Witness")
                    last = env.render().copy()
                else:
                    first, last, hit = witness(env, seed, start, path, goal)
                check(
                    r["frames"] == [sha(v.tobytes()) for v in (first, last)], "Different rendering"
                )
                check(hit == r["reached"], "Different trace")
            data[name] = dict(count=len(ids), digest=db.digest, indices=ids)
            if upstream:
                data[name].update(mismatch_with_random_reset=mismatches)
            print(name, "verified", len(ids), flush=True)
    finally:
        close_env(env)
    return dict(
        evaluator=SOURCE if upstream else "stable-worldmodel 0.1.0",
        pymunk=pymunk.version,
        checks=data,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    name = "upstream" if args.upstream else "native"
    emit(FOLDER / (name + ".json"), verify(args.upstream), args.write)
