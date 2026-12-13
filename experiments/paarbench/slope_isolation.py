"""Change the other 49 synthetic episodes and compare the untouched row after every update."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def sample(i, replace, n):
    rng = np.random.default_rng(1119 + i)
    p = rng.normal(size=(n, 6, 4)).astype("f")
    rgb = rng.integers(0, 256, size=(n, 6, 224, 224, 3), dtype="uint8")
    u = rng.normal(size=(n, 1, 10)).astype("f")
    plans = rng.normal(size=(n, 5, 10)).astype("f")
    if replace:
        p[1:] = p[1:] * 1.6 + 2.0
        rgb[1:] = 255 - rgb[1:]
        u[1:] *= -1
        plans[1:] *= -1
    return (
        {"visual": rgb, "proprio": p},
        torch.as_tensor(u, device="cuda"),
        torch.as_tensor(plans, device="cuda"),
    )


def replay(adapter, pre, wm, replace, n):
    adapter.on_episode_start({}, {})
    if (
        adapter.rows is not None
        or adapter.raw
        or adapter.coef is not None
        or not adapter.guard.is_pristine()
    ):
        raise ValueError("Reset")
    rows = []
    for j in range(7):
        obs, u, plan = sample(j, replace, n)
        adapter.on_transition({}, u, obs, 5)
        adapter.before_plan({})
        features = pre.transform_obs({k: v[:, -1:] for k, v in obs.items()})
        images = {k: v.to("cuda") for k, v in features.items()}
        plan.requires_grad_()
        prediction, _ = wm.rollout(images, plan)
        v = prediction["visual"]
        grad = torch.autograd.grad(v[0, -1].square().mean(), plan)[0]
        if (
            not torch.isfinite(grad).all()
            or not grad[0].abs().max() > 0
            or grad[1:].count_nonzero()
        ):
            raise ValueError("Crossed gradient")
        stats = adapter.rows
        rows.append(
            [
                t.detach().cpu().clone()
                for t in (
                    v[0],
                    grad[0],
                    stats.w[0],
                    stats.m[0],
                    stats.v[0],
                    stats.count[0],
                    adapter.coef[0],
                    v[1],
                )
            ]
        )
    return rows


def run(setting, rule, n):
    from paarbench import methods
    from paarbench.settings import SETTINGS
    from paarbench.world_model import load_world_model
    from preprocessor import Preprocessor

    torch.set_num_threads(2)
    torch.manual_seed(1777)
    wm = load_world_model(SETTINGS[setting].base_path)
    pre = Preprocessor(
        torch.zeros(2), torch.ones(2), None, None, torch.zeros(4), torch.ones(4), lambda x: x
    )
    adapter = methods.load("fiber_slope").build(wm=wm, preprocessor=pre, training_rule=rule)
    a = replay(adapter, pre, wm, False, n)
    b = replay(adapter, pre, wm, True, n)
    adapter.on_episode_start({}, {})
    if (
        adapter.rows is not None
        or adapter.raw
        or adapter.coef is not None
        or not adapter.guard.is_pristine()
    ):
        raise ValueError("Final reset")
    report = []
    for first, second in zip(a, b):
        if not all(
            torch.equal(x, y) and x.isfinite().all() for x, y in zip(first[:-1], second[:-1])
        ):
            raise ValueError("Different isolated rows")
        if (
            torch.equal(first[-1], second[-1])
            or float(first[5]) <= 0
            or not first[3].count_nonzero()
        ):
            raise ValueError("No active contrast or update")
        report.append(
            dict(
                count=int(first[5]),
                gradient_peak=float(first[1].abs().max()),
                neighbor_difference=float((first[-1] - second[-1]).abs().max()),
            )
        )
    return dict(
        encoder=setting, objective=rule, batch=n, exact=True, max_cross_gradient=0, records=report
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batch", type=int, default=50)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = []
    for task, rule in (("pushobj", "slope"), ("pusht", "slope"), ("pushobj", "continued")):
        result.append(run(task, rule, args.batch))
        print(task, rule, "row 0 exact after all seven steps", flush=True)
    if args.out:
        with args.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
