"""Offline check of actuator gradients. Never load evaluation tasks or the simulator.

For 200 held-out training windows per encoder, optimize commands to match the
sixth token and check where the inferred fingertip would finish. This diagnostic
says nothing about where the object ends up. It does not produce benchmark scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .calibration import errors, forecast, prepare
from .charts import Chart
from .features import SETTINGS


def check(wm, x, start, goal, endpoint, coeff, chart, strength, mix):
    from datasets.pusht_dset import ACTION_MEAN, ACTION_STD

    mean, std = ACTION_MEAN.to(x), ACTION_STD.to(x)
    actions = ((x.new_zeros(len(x), 5, 5, 2) - mean) / std).requires_grad_()
    weights = (2.0 ** torch.arange(1, 6, device=x.device)) / 63
    opt = torch.optim.Adam([actions], lr=0.1)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        command = mean + std * actions
        z, p = forecast(wm, x, start, command, coeff, mix=mix)
        if strength:
            z = torch.lerp(z, chart(z, p[..., :2]), strength)
        loss = (z - goal).square().mean(-1)
        objective = ((loss * weights).sum(-1) / 6).sum()
        objective.backward()
        opt.step()
        sch.step()
    with torch.no_grad():
        command = mean + std * actions
        z, p = forecast(wm, x, start, command, coeff, mix=mix)
        if strength:
            z = torch.lerp(z, chart(z, p[..., :2]), strength)
        err = p[:, -1, :2] - endpoint
        return dict(
            width=len(p),
            position=errors(err, True),
            within20=int((err.norm(dim=-1) < 20).sum()),
            latent=errors(z - goal),
            effort=float(actions.square().mean().sqrt()),
        )


def run(folder, target, name, count):
    from paarbench.world_model import load_world_model

    tr, pv, z, _, coef, digest = prepare(folder, name)
    wm = load_world_model(Path("checkpoints") / name, device="cuda")
    wm.eval()
    wm.requires_grad_(False)
    val = torch.where(~tr)[0]
    rng = torch.Generator().manual_seed(115921)
    idx = val[torch.randperm(len(val), generator=rng)[:count]]
    args = (wm, z[idx, :1], pv[idx, :1], z[idx, -1:], pv[idx, -1, :2], coef)
    stats = {"setting": name, "checkpoint": digest, "results": []}
    for penalty in (None, 0.4, 2.0):
        chart = None
        if penalty:
            chart = Chart().cuda().requires_grad_(False)
            path = target / f"{name}-{penalty}-20.pt"
            chart.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
        for mix, strength in [(0, 0), (0.8, 0)] if not penalty else [(0.8, 0.5), (0.8, 1.0)]:
            record = check(*args, chart, strength, mix)
            record.update(penalty=penalty, mix=mix, strength=strength)
            stats["results"].append(record)
            print(name, penalty, mix, strength, record["within20"], record["position"], flush=True)
    out = target / f"{name}-plan.json"
    out.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("../../scratch/tokens"))
    cli.add_argument("--target", type=Path, default=Path("../../scratch/short"))
    cli.add_argument("--names", nargs="+", default=SETTINGS)
    cli.add_argument("--count", type=int, default=200)
    options = cli.parse_args()
    torch.set_num_threads(1)
    for setting in options.names:
        run(options.folder, options.target, setting, options.count)
