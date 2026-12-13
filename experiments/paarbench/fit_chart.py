"""Fit visual response axes on optional training data, with episode-wise validation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .calibration import errors, fit, forecast, prepare
from .charts import Chart, key
from .features import SETTINGS

SEED = 150820
BATCH = 1024
EPOCHS = 60


def setup(z, pv, coef):
    model = Chart().to(z)
    with torch.no_grad():
        model.prior.copy_(coef)
        model.center.copy_(z.mean(0))
        model.scale.copy_(z.std(0).clamp_min(0.02))
        x = (z - model.center) / model.scale
        y = (pv - 256.0) / 150.0
        model.linear.weight.copy_(fit(x, y - y.mean(0), 0.001).T)
        model.linear.bias.copy_(y.mean(0))
    return model


def optimize(params, size, objective, callback):
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.02, fused=True)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00005)
    for epoch in range(1, EPOCHS + 1):
        for ids in torch.randperm(size, device="cuda").split(BATCH):
            loss = objective(ids)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
        if epoch == 1 or epoch % 10 == 0:
            with torch.no_grad():
                callback(epoch)


def run(folder, target, name, penalties):
    from paarbench.world_model import load_world_model

    start = time.monotonic()
    target.mkdir(exist_ok=True, parents=True)
    wm = load_world_model(Path("checkpoints") / name, device="cuda")
    wm.eval()
    wm.requires_grad_(False)
    torch.manual_seed(SEED)
    tr, pv, z, cmd, coef, digest = prepare(folder, name)
    val = ~tr
    pred, est = forecast(wm, z[:, :1], pv[:, :1], cmd, coef)
    pv, est = pv[..., :2], est[..., :2]
    x, y = (t[tr].flatten(0, 1) for t in (z, pv))
    net = setup(x, y, coef)
    stats = dict(
        encoder=key(wm),
        source=digest,
        seed=SEED,
        train=int(tr.sum()),
        validation=int(val.sum()),
        baseline=errors((z[:, 1:] - pred)[val]),
        measurements=[],
        curves=[],
    )

    def read_loss(ids):
        q = (y[ids] - 256.0) / 150.0
        return (net.decode(x[ids]) - q).square().mean()

    def position_error(visual, physical):
        return errors(net.decode(visual) * 150 + 256 - physical, True)

    def measure(epoch):
        record = dict(
            epoch=epoch,
            observed=position_error(z[val], pv[val]),
            predicted=position_error(pred[val], pv[val, 1:]),
        )
        stats["measurements"].append(record)
        print(name, record, round(time.monotonic() - start, 1), flush=True)

    measure(0)
    optimize([*net.read.parameters(), *net.linear.parameters()], len(x), read_loss, measure)
    net.requires_grad_(False)
    net.axes.requires_grad_(True)
    anchor = {k: v.clone() for k, v in net.axes.state_dict().items()}
    forecast_z, position, truth = (t[tr].flatten(0, 1) for t in (pred, est, z[:, 1:]))
    original = pred[val]
    target_z = z[val, 1:]
    for coeff in penalties:
        net.axes.load_state_dict(anchor)
        torch.manual_seed(SEED + 1)

        def axis_loss(ids):
            updated = net(forecast_z[ids], position[ids])
            back = net.decode(updated)
            mse = (updated - truth[ids]).square().mean()
            penalty = (back - (position[ids] - 256) / 150).square().mean()
            return mse + coeff * penalty

        def check(epoch):
            updated = net(original, est[val])
            diag = dict(
                penalty=coeff,
                epoch=epoch,
                corrected=errors(updated - target_z),
                recovered=position_error(updated, pv[val, 1:]),
                displacement=errors(updated - original),
            )
            stats["curves"].append(diag)
            if epoch == 20:
                state = {k: v.cpu() for k, v in net.state_dict().items()}
                torch.save(state, target / f"{name}-{coeff}-20.pt")
            ratio = sum(diag["corrected"]) / sum(stats["baseline"])
            print(name, coeff, epoch, round(ratio, 5), diag["recovered"], flush=True)

        optimize(net.axes.parameters(), len(truth), axis_loss, check)
        checkpoint = {k: v.cpu() for k, v in net.state_dict().items()}
        torch.save(checkpoint, target / f"{name}-{coeff}.pt")
    out = target / f"{name}.json"
    out.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("../../scratch/tokens"))
    cli.add_argument("--target", type=Path, default=Path("../../scratch/charts"))
    cli.add_argument("--names", nargs="+", default=SETTINGS)
    cli.add_argument("--penalties", type=float, nargs="+", default=[0.0, 0.4, 2.0])
    options = cli.parse_args()
    torch.set_num_threads(1)
    for setting in options.names:
        run(options.folder, options.target, setting, options.penalties)
