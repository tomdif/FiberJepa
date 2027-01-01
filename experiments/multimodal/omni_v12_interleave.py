"""A/B test for environment switching contaminating the next observation.
Only runs archived commands, independent of the controller. Each trajectory
is compared with the same images from a one-environment process.
"""

from pathlib import Path

import numpy as np

from fiber import evaluate

from . import omni_v12_foundation_eval as f
from .omni_v12_cache import file_digest, save_json


def run():
    root = f.OUT.parent
    dest = root / "interleave"
    dest.mkdir(exist_ok=True, parents=True)
    ts = f.TASKS
    db = {t: f.Packed(t, "joint") for t in ts}
    old = {}
    ref = {}
    for t in ts:
        manifest = f.read(root / "rgb_drift/rtx.json")["inputs"][t]
        p = f.BASE / f"results/multimodal/omni_v5/joint/fiber_v5_omni/{t}_omni_cem.json"
        assert file_digest(p) == manifest["input"]
        old[t] = f.read(p)["records"][:8]
        p = root / f"rgb_drift/rtx_{t}.npz"
        assert file_digest(p) == manifest["out"]
        with np.load(p) as pack:
            ref[t] = pack["frames"][0]
    for name in ["mixed", "isolated"]:

        def measure(env, i, t):
            f.seed(125900 + i)
            db[t].configure(env, i, i)
            x = env.render().copy()
            for u in old[t][i]["actions"][:4]:
                env.step(np.array(u, dtype=np.float64))
            z = np.stack([x, env.render().copy()])
            delta = np.abs(ref[t][i].astype(int) - z)
            return dict(
                i=i,
                x=f.sha(x),
                y=f.sha(z[1]),
                maximum=delta.max(axis=(1, 2, 3)).tolist(),
                mae=delta.mean(axis=(1, 2, 3)).tolist(),
                count=(delta != 0).any(-1).sum((1, 2)).tolist(),
            )

        report = {t: [] for t in ts}
        for group in [ts] if name == "mixed" else [[k] for k in ts]:
            envs = {t: evaluate.make_env(t) for t in group}
            try:
                for i in range(8):
                    for t in group:
                        report[t].append(measure(envs[t], i, t))
            finally:
                for env in envs.values():
                    evaluate.close_env(env)
        for t, r in report.items():
            print(
                name,
                t,
                "max",
                np.max([x["maximum"] for x in r]),
                "mae",
                np.mean([x["mae"] for x in r]),
                "counts",
                [m["count"][1] for m in r],
                flush=True,
            )
        save_json(
            dest / f"{name}.json",
            dict(
                code=file_digest(Path(__file__)),
                source=file_digest(root / "rgb_drift/rtx.json"),
                tasks=report,
            ),
        )


if __name__ == "__main__":
    run()
