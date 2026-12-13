"""Planner diagnostics on videos from the optional training corpus.

The position metric is a forecast from an actuator response fit on the
training partition. It is never a simulated benchmark success rate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .calibration import forecast, prepare
from .charts import key
from .delta import Delta, history
from .delta_probe import optimize
from .features import SETTINGS, checksum
from .fit_delta import collect, evaluate
from .fit_slope import CANDIDATES, DELTA, ROOT, initial


class Blend:
    """Interpolate between Chart and a path-conditioned neural correction."""

    def __init__(self, field, fraction):
        self.net = field
        self.fraction = fraction

    def __call__(self, x, z, chart, path):
        updated = self.net(x, z, chart, path)
        if self.fraction == 0.5:
            return 0.5 * (chart + updated)
        return torch.lerp(chart, updated, self.fraction)


def alignment(wm, field, chart, x, start, goal, target, coef):
    """Compare directions at zero physical commands. No weights or actions are updated."""
    from datasets.pusht_dset import ACTION_STD

    a = x.new_zeros((len(x), 5, 5, 2), requires_grad=True)
    u = a * ACTION_STD.to(x)
    z, p = forecast(wm, x, start, u, coef)
    projected = chart(z, p[..., :2])
    prediction = field(x, z, projected, history(start, p, u))
    weights = (2.0 ** torch.arange(1, 6, device=x.device)) / 63
    visual = ((prediction - goal).square().mean(-1) * weights).mean(1)
    end = (p[:, -1, :2] - target).square().sum(-1)
    dv = torch.autograd.grad(visual.sum(), a, retain_graph=True)[0].flatten(1)
    dp = torch.autograd.grad(end.sum(), a)[0].flatten(1)
    cos = F.cosine_similarity(dv, dp, dim=-1)
    if not cos.isfinite().all():
        raise ValueError("Nonfinite derivative")
    return dict(mean=float(cos.mean()), median=float(cos.median()), opposed=int((cos < 0).sum()))


def run(folder, out, name, mode):
    from paarbench.world_model import load_world_model

    where = out / name
    src = json.loads((where / "training.json").read_text())
    tr, pv, z, cmd, coef, digest = prepare(folder, name)
    wm = load_world_model(Path("checkpoints") / name, device="cuda")
    wm.eval()
    wm.requires_grad_(False)
    chart, net, hash1, hash2 = initial(wm, DELTA, name)
    signature = key(wm)
    if (
        src["preview"]
        or src["encoder"] != signature
        or src["chart"] != hash1
        or src["initial"] != hash2
    ):
        raise ValueError("Source mismatch")
    fields = {"delta": net}
    for tag in CANDIDATES:
        path = where / f"{tag}_{signature[:16]}.pt"
        if checksum(path) != src["fits"][tag]["sha256"]:
            raise ValueError("Wrong auxiliary")
        weight = torch.load(path, map_location="cpu", weights_only=True)
        fields[tag] = Delta().cuda().eval().requires_grad_(False)
        fields[tag].load_state_dict(weight["model"], strict=True)
    val = torch.where(~tr)[0]
    rng = torch.Generator().manual_seed(115921)
    order = val[torch.randperm(len(val), generator=rng)]
    idx = order[:200] if mode == "pilot" else order[200:]
    data = collect(wm, chart, z[idx], pv[idx], cmd[idx], coef)
    stats = dict(setting=name, model=digest, mode=mode, n=len(idx), seed=115921, conditions={})
    for key_, net in fields.items():
        for strength in (0.5, 1.0, 0.25) if mode == "pilot" and key_ == "slope" else (0.5,):
            variant = Blend(net, strength)
            full = evaluate(variant(*data[:-1]), z[idx])
            args = (wm, variant, chart, z[idx, :1], pv[idx, :1], z[idx, -1:], pv[idx, -1, :2], coef)
            cos = alignment(*args)
            score = optimize(*args)
            tag = f"{key_}_{strength:g}"
            stats["conditions"][tag] = dict(probe=score, aligned=cos, validation=full)
            print(
                name,
                mode,
                tag,
                score["within20"],
                score["position"],
                round(cos["mean"], 5),
                round(full["mse"][-1], 6),
                flush=True,
            )
    with (where / f"{mode}.json").open("x") as f:
        json.dump(stats, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("pilot", "remaining"))
    cli.add_argument("--settings", nargs="+", choices=SETTINGS, default=SETTINGS)
    cli.add_argument("--folder", type=Path, default=Path("../../scratch/tokens"))
    cli.add_argument("--out", type=Path, default=ROOT)
    args = cli.parse_args()
    torch.set_num_threads(2)
    for name in args.settings:
        run(args.folder, args.out, name, args.mode)
