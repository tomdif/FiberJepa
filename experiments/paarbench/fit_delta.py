"""Fit a frozen residual to predicted visual displacements on the original training videos."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .calibration import errors, forecast, prepare
from .charts import Chart, key
from .delta import Delta, history
from .features import SETTINGS, checksum

SEED = 564903
EPOCHS = 60
BATCH = 1536
CHARTS = Path("../../models/paar-charts")


def load_chart(signature, root):
    path = root / f"chart_{signature[:16]}.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["encoder"] != signature:
        raise ValueError("Incorrect chart")
    field = Chart()
    field.load_state_dict(data["model"], strict=True)
    return field.eval().requires_grad_(False).cuda(), checksum(path)


@torch.no_grad()
def collect(wm, chart, z, pv, cmd, coef):
    base, estimated = forecast(wm, z[:, :1], pv[:, :1], cmd, coef)
    adjusted = chart(base, estimated[..., :2])
    features = history(pv[:, :1], estimated, cmd)
    return (z[:, :1].expand_as(base), base, adjusted, features, z[:, 1:])


def loss(output, measured, initial):
    """Match the observed increment and the amount of visual motion."""
    error = (output - measured).square().mean(-1)
    scale = (measured - initial).norm(dim=-1)
    relative = ((output - initial).norm(dim=-1) - scale).square() / output.shape[-1]
    return (error + 0.25 * relative).mean()


def evaluate(predictions, visual):
    first = visual[:, :1]
    exact = visual[:, 1:]
    mse = errors(predictions - exact)
    amount = (predictions - first).norm(dim=-1)
    target = (exact - first).norm(dim=-1)
    size = (amount - target).abs().mean(0)
    return dict(mse=mse, length_mae=[round(float(v), 8) for v in size])


def criterion(results, reference):
    # Mean relative error by step, with half the total weight on the final step.
    ratio = [a / b for a, b in zip(results["mse"], reference["mse"])]
    return 0.5 * (sum(ratio) / len(ratio) + ratio[-1])


def run(folder, out, charts, setting):
    from paarbench.world_model import load_world_model

    tic = time.monotonic()
    torch.set_num_threads(2)
    wm = load_world_model(Path("checkpoints") / setting, device="cuda")
    wm.eval()
    wm.requires_grad_(False)
    signature = key(wm)
    chart, chart_sha = load_chart(signature, charts)
    train, pv, z, cmd, coef, digest = prepare(folder, setting)
    with torch.no_grad():
        val = collect(wm, chart, z[~train], pv[~train], cmd[~train], coef)
        # Each contiguous interval of one through five chunks is counted
        # once. Evaluate only the original full-length validation windows.
        raw = [
            collect(wm, chart, z[train, j:], pv[train, j:], cmd[train, j:], coef) for j in range(5)
        ]
        table = [torch.cat([w.flatten(0, 1) for w in parts]) for parts in zip(*raw)]
        del raw
        if not all(t.isfinite().all() for t in [*table, *val]):
            raise ValueError("Nonfinite training input")
    start = evaluate(val[1], z[~train])
    reference = evaluate(val[2], z[~train])
    print(setting, len(table[0]), start["mse"], reference["mse"], flush=True)
    torch.manual_seed(SEED)
    net = Delta().cuda()
    net.center.copy_(chart.center)
    net.scale.copy_(chart.scale)
    params = list(net.parameters())
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.03, fused=True)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00004)
    result = dict(
        encoder=signature,
        seed=SEED,
        chart=chart_sha,
        source=digest,
        training=int(train.sum()),
        validation=int((~train).sum()),
        intervals=len(table[0]),
        parameters=sum(t.numel() for t in params),
        bridge=start,
        chart_reference=reference,
        validation_curve=[],
    )
    best = float("inf")
    out.mkdir(exist_ok=True, parents=True)
    file = out / f"delta_{signature[:16]}.pt"
    if file.exists():
        raise FileExistsError(file)
    for epoch in range(1, EPOCHS + 1):
        net.train()
        total = torch.zeros(1, device="cuda")
        for index in torch.randperm(len(table[0]), device="cuda").split(BATCH):
            x, base, anchor, motion, target = (v[index] for v in table)
            y = net(x, base, anchor, motion)
            error = loss(y, target, x)
            opt.zero_grad(set_to_none=True)
            error.backward()
            opt.step()
            total += error.detach() * len(index)
        sch.step()
        if epoch == 1 or epoch % 5 == 0:
            net.eval()
            with torch.no_grad():
                score = evaluate(net(*val[:-1]), z[~train])
            value = criterion(score, reference)
            score.update(epoch=epoch, criterion=value, objective=(total / len(table[0])).item())
            result["validation_curve"].append(score)
            print(
                setting,
                epoch,
                round(value, 5),
                [round(a, 5) for a in score["mse"]],
                round(time.monotonic() - tic, 2),
                flush=True,
            )
            if value < best:
                best = value
                state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                result.update(epoch=epoch, criterion=value)
    with file.open("xb") as f:
        torch.save(
            dict(
                encoder=signature,
                task=setting,
                model=state,
                seed=SEED,
                epoch=result["epoch"],
                chart=chart_sha,
            ),
            f,
        )
    result["weight_sha256"] = checksum(file)
    with (out / (setting + ".json")).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Selected", result["epoch"], result["criterion"], checksum(file), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("../../scratch/tokens"))
    cli.add_argument("--out", type=Path, default=Path("../../scratch/delta"))
    cli.add_argument("--charts", type=Path, default=CHARTS)
    cli.add_argument("--settings", nargs="+", choices=SETTINGS, default=SETTINGS)
    args = cli.parse_args()
    for setting in args.settings:
        run(args.folder, args.out, args.charts, setting)
