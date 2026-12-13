"""Offline action optimization on the same validation subset as the Chart diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .calibration import errors, forecast, prepare
from .charts import key
from .delta import Delta, history
from .features import SETTINGS
from .fit_delta import CHARTS, load_chart


def optimize(wm, field, chart, x, start, goal, target, coeff):
    from datasets.pusht_dset import ACTION_MEAN, ACTION_STD

    mean, std = ACTION_MEAN.to(x), ACTION_STD.to(x)
    actions = ((x.new_zeros(len(x), 5, 5, 2) - mean) / std).requires_grad_()
    weights = (2.0 ** torch.arange(1, 6, device=x.device)) / 63
    opt = torch.optim.Adam([actions], lr=0.1)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)

    def predict():
        u = mean + std * actions
        z, p = forecast(wm, x, start, u, coeff)
        initial = chart(z, p[..., :2])
        if field is None:
            return initial, p
        return field(x, z, initial, history(start, p, u)), p

    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        z, _ = predict()
        error = (z - goal).square().mean(-1)
        objective = ((error * weights).sum(-1) / 6).sum()
        objective.backward()
        opt.step()
        sch.step()
    with torch.no_grad():
        z, p = predict()
        err = p[:, -1, :2] - target
        return dict(
            n=len(p),
            position=errors(err, True),
            within20=int((err.norm(dim=-1) < 20).sum()),
            latent=errors(z - goal),
            effort=float(actions.square().mean().sqrt()),
        )


def run(folder, out, name):
    from paarbench.world_model import load_world_model

    tr, pv, z, _, coef, digest = prepare(folder, name)
    wm = load_world_model(Path("checkpoints") / name, device="cuda")
    wm.eval()
    wm.requires_grad_(False)
    signature = key(wm)
    chart, h = load_chart(signature, CHARTS)
    source = torch.load(out / f"delta_{signature[:16]}.pt", map_location="cpu", weights_only=True)
    if source["encoder"] != signature or h != source["chart"]:
        raise ValueError("Unmatched embeddings")
    field = Delta().cuda().requires_grad_(False).eval()
    field.load_state_dict(source["model"], strict=True)
    val = torch.where(~tr)[0]
    rng = torch.Generator().manual_seed(115921)
    idx = val[torch.randperm(len(val), generator=rng)[:200]]
    report = dict(setting=name, checkpoint=digest, encoder=signature)
    for method in ("chart", "delta"):
        values = optimize(
            wm,
            field if method == "delta" else None,
            chart,
            z[idx, :1],
            pv[idx, :1],
            z[idx, -1:],
            pv[idx, -1, :2],
            coef,
        )
        print(name, method, values["within20"], values["position"], flush=True)
        report[method] = values
    with (out / (name + "-probe.json")).open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("../../scratch/tokens"))
    cli.add_argument("--out", type=Path, default=Path("../../scratch/delta"))
    options = cli.parse_args()
    torch.set_num_threads(2)
    for name in SETTINGS:
        run(options.folder, options.out, name)
