"""How much does the upstream random reset change a fixed, recorded PushT action trace?"""

import argparse
from pathlib import Path

import numpy as np

from .transcript import FITS, check, emit, read, sha
from .turn_methods import PUBLIC
from .turn_public import OUT
from .turn_return import FOLDER

REPORT = FOLDER / "reset.json"
ALTERNATIVES = (42, 8182623, 1849, 375171, 11193475, None)


def reset(env, case, prior, i):
    from fiber.hbench import setup

    if prior is None:
        start = case["state"][0].copy()
        env.reset(seed=42 + i, options=dict(state=start, goal_state=start.copy()))
        env._set_goal_state(case["state"][1])
    else:
        setup(env, "pusht", case, prior + i)


def study(root):
    from fiber.evaluate import close_env
    from fiber.hbench import load_panel, make

    env = make("pusht")
    cases = load_panel("pusht")
    check(len(cases) == 50, "Images")
    output = []
    try:
        for i, c in enumerate(cases):
            poses = []
            for prior in ALTERNATIVES:
                reset(env, c, prior, i)
                pose = env._get_obs()
                pic = env.render()
                if prior == 42:
                    base = pose.copy()
                    rgb = pic.copy()
                d = np.abs(c["pixels"][0].astype(float) - pic)
                poses.append(
                    dict(
                        prior=prior,
                        seed=(prior if prior is not None else 42) + i,
                        state=sha(pose.tobytes()),
                        image=sha(pic.tobytes()),
                        start=sha(c["pixels"][0].tobytes()),
                        pose_difference=float(np.abs(base - pose).max()),
                        image_changed=bool(not np.array_equal(rgb, pic)),
                        mean_abs_rgb=float(d.mean()),
                        pixels_changed=int((d.max(2) > 0).sum()),
                        velocity=float(np.linalg.norm(c["state"][0][-2:])),
                    )
                )
            output.append(dict(case=i, alternatives=poses))
        results = {}
        digests = {}
        for k in PUBLIC:
            traces = []
            for s in FITS:
                path = root / "pusht" / str(s) / (k + ".json")
                digests[str(Path("results/shared/turn-public") / path.relative_to(root))] = sha(
                    path.read_bytes()
                )
                rows = read(path)["records"]
                for i, (r, c) in enumerate(zip(rows, cases, strict=True)):
                    u = np.asarray(r["actions"], dtype="<f4").astype(float)
                    values = []
                    for prior in ALTERNATIVES:
                        reset(env, c, prior, i)
                        first = 0
                        for j, a in enumerate(u, 1):
                            _, _, hit, stop, _ = env.step(a)
                            check(not stop, "Time")
                            if hit:
                                first = j
                                break
                        values.append(first)
                    check(values[0] == r["first_hit"], "Original replay failed")
                    traces.append([s, i, *values])
            a = np.asarray(traces)[:, 2:]
            results[k] = dict(
                traces=traces,
                solved=(a > 0).sum(0).tolist(),
                ever_changed=int((a != a[:, :1]).any(1).sum()),
                different_success=(((a > 0) != (a[:, :1] > 0)).sum(0)).tolist(),
            )
            print(k, results[k]["solved"], flush=True)
    finally:
        close_env(env)
    return dict(seeds=list(ALTERNATIVES), files=digests, poses=output, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    emit(REPORT, study(args.root), args.write)
