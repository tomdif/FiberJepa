"""Measure and fit an actuator correction to frozen PAARBench visual forecasts.

Only the optional training split is read. Each sequence contributes six
images and the 25 commands between them. Split before estimating any
network or regression. Never query evaluation outcomes or target data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .features import SETTINGS
from .fiber_bridge.adapter import lift, response

WIDTHS = (2, 5, 9, 14)


def basis(p, width):
    """Bounded extrapolation of a polynomial basis of pusher position."""
    x, y = ((p.clamp(-24, 536) - 256) / 180).unbind(-1)
    points = [x, y]
    for d in range(2, 5):
        if width > len(points):
            points.extend(x**i * y ** (d - i) for i in range(d + 1))
    return torch.stack(points, -1)


def fit(a, b, penalty):
    """Solve in double with a relative Tikhonov penalty on feature scales."""
    a, b = (v.reshape(-1, v.shape[-1]).double() for v in (a, b))
    cov = a.T @ a
    return torch.linalg.solve(cov + penalty * cov.diag().clamp_min(1.0e-8).diag(), a.T @ b).float()


def predict(wm, z0, pn, act, estimated, mix=0.8):
    prop = wm.encode_proprio(pn).repeat(1, 1, wm.num_proprio_repeat)
    action = wm.encode_act(act).repeat(1, 1, wm.num_action_repeat)
    condition = wm.encode_proprio(estimated.clamp(-5.0, 5.0)).repeat(1, 1, wm.num_proprio_repeat)
    z = torch.cat([z0, prop, action[:, :1]], -1).unsqueeze(2)
    for i in range(act.shape[1]):
        y = wm.predict(z[:, -wm.num_hist :])[:, -1:, 0]
        sensory = y[..., 384 : -wm.action_dim]
        feat = torch.lerp(sensory, condition[:, i : i + 1], mix)
        j = min(i + 1, act.shape[1] - 1)
        next_z = torch.cat([y[..., :384], feat, action[:, j : j + 1]], -1)
        z = torch.cat([z, next_z.unsqueeze(2)], 1)
    return z[:, 1:, 0, :384]


def forecast(wm, z0, pv, u, coef, mix=0.8):
    from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD

    act = ((u - ACTION_MEAN.to(u)) / ACTION_STD.to(u)).flatten(2)
    p = lift(coef.expand(len(pv), 2, 2), pv, u)
    p_n, est = [(v - PROPRIO_MEAN.to(v)) / PROPRIO_STD.to(v) for v in (pv, p)]
    chunks = zip(*(t.split(256) for t in (z0, p_n, act, est)))
    return torch.cat([predict(wm, *t, mix) for t in chunks]), p


def errors(y, measurement=False):
    if measurement:
        q = y.norm(dim=-1)
        return [round(float(x), 5) for x in (q.mean(), q.median(), q.quantile(0.95))]
    return [round(float(v), 10) for v in y.square().mean((0, 2))]


def calibrate(z, pv, predicted, est, train, width, penalty):
    pv = pv[..., :2]
    feat = basis(pv, width)
    dz = z[:, 1:] - z[:, :1]
    df = feat[:, 1:] - feat[:, :1]
    dp = basis(est[..., :2], width) - feat[:, :1]
    read = fit(dz[train], df[train], penalty)
    code = dp - (predicted - z[:, :1]) @ read
    dy = z[:, 1:] - predicted
    # Learn to restore the components that covary with the forecast error.
    write = fit(code[train], dy[train], 0.01)
    plain = fit(df[train], dz[train], 0.01)
    return read, write, plain, code


def prepare(folder, name):
    data = torch.load(folder / (name + ".pt"), weights_only=True, map_location="cuda")
    pv, z = data["sensor"], data["z"]
    # Off-screen pusher locations cannot be reconstructed from the video.
    valid = ((pv[..., :2] - 256).abs() < 238).all(dim=-1).all(dim=-1)
    train = data["fit"][valid]
    pv, z, cmd = pv[valid], z[valid], data["commands"][valid].view(-1, 5, 5, 2)
    if not z.isfinite().all() or z.shape[1:] != (6, 384):
        raise ValueError("Visual calibration shape")
    sub = torch.stack([pv[:, i : i + 6] for i in range(0, 25, 5)], 1)
    coef = response(cmd[train].reshape(1, -1, 5, 2), sub[train].reshape(1, -1, 6, 4))
    return train, pv[:, ::5], z, cmd, coef, data["digest"]


@torch.no_grad()
def run(folder, name, target):
    from paarbench.world_model import load_world_model

    train, pv, z, cmd, coef, digest = prepare(folder, name)
    wm = load_world_model(Path("checkpoints") / name, device="cuda")
    wm.eval()
    wm.requires_grad_(False)
    initial = z[:, :1], pv[:, :1], cmd, coef
    pred, est = forecast(wm, *initial)
    truth = z[:, 1:]
    delta = truth - z[:, :1]
    val = ~train
    raw = forecast(wm, *(v[val] for v in initial[:3]), coef, mix=0.0)[0]
    out = dict(
        train=int(train.sum()),
        validation=int(val.sum()),
        network=digest,
        response=coef[0].tolist(),
        position=errors((pv[val, 1:] - est[val])[..., :2], True),
        repeat=errors(delta[val]),
        frozen=errors((truth[val] - raw)),
        bridge=errors((truth - pred)[val]),
        variants=[],
    )
    print(name, out, flush=True)
    target.mkdir(exist_ok=True, parents=True)
    for width in WIDTHS:
        for penalty in (0.001, 0.03, 0.3):
            read, write, plain, code = calibrate(z, pv, pred, est, train, width, penalty)
            observed = pv[:, 1:, :2] - pv[:, :1, :2]
            actual = observed[val] - 180 * (delta[val] @ read)[..., :2]
            estimated = observed[val] - 180 * ((pred[val] - z[val, :1]) @ read)[..., :2]
            e = (truth - pred)[val]
            c = code[val]
            results = dict(
                width=width,
                penalty=penalty,
                sensor=errors(actual, True),
                forecast=errors(estimated, True),
                corrected=errors(e - c @ write),
                plain=errors(e - c @ plain),
                recovered=errors(estimated - 180 * (c @ write @ read)[..., :2], True),
            )
            print(results, flush=True)
            out["variants"].append(results)
            np.savez(
                target / f"{name}-{width}-{penalty}.npz",
                read=read.cpu().numpy(),
                write=write.cpu().numpy(),
                plain=plain.cpu().numpy(),
                response=coef.cpu().numpy(),
            )
    (target / (name + ".json")).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("../../scratch/tokens"))
    cli.add_argument("--target", type=Path, default=Path("../../scratch/fits"))
    cli.add_argument("--names", nargs="+", default=SETTINGS)
    options = cli.parse_args()
    torch.set_num_threads(1)
    for setting in options.names:
        run(options.folder, setting, options.target)
