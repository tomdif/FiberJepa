"""Test whether a latent adjustment should explicitly preserve actuator position."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .calibration import prepare
from .charts import key
from .delta import Delta
from .delta_probe import optimize
from .features import SETTINGS
from .fit_delta import CHARTS, collect, evaluate, load_chart


class Variant:
    def __init__(self, chart, delta, method):
        self.chart, self.delta, self.method = chart, delta, method

    def __call__(self, x, z, initial, path):
        return constrain(self.method, self.chart, initial, self.delta(x, z, initial, path))


def constrain(method, chart, initial, changed):
    if method == "half":
        return (initial + changed) * 0.5
    if method == "retain":
        return chart(changed, chart.decode(initial) * 150 + 256)
    if method == "tangent":
        new = chart.decode(changed)
        return changed + initial - chart(initial, new * 150 + 256)
    raise ValueError(method)


def check(folder, out, name):
    from paarbench.world_model import load_world_model

    tr, pv, z, cmd, coef, digest = prepare(folder, name)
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
    held = collect(wm, chart, z[val], pv[val], cmd[val], coef)
    for method in ("retain", "half", "tangent"):
        variant = Variant(chart, field, method)
        metrics = evaluate(variant(*held[:-1]), z[val])
        values = optimize(
            wm, variant, chart, z[idx, :1], pv[idx, :1], z[idx, -1:], pv[idx, -1, :2], coef
        )
        print(name, method, values["within20"], values["position"], metrics["mse"][-1], flush=True)
        report[method] = dict(probe=values, validation=metrics)
    with (out / (name + "-guard.json")).open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("../../scratch/tokens"))
    cli.add_argument("--out", type=Path, default=Path("../../scratch/delta"))
    options = cli.parse_args()
    torch.set_num_threads(2)
    for name in SETTINGS:
        check(options.folder, options.out, name)
