"""Train a visual displacement correction with a directional planning loss.

All training inputs and validation windows come from the optional training
corpus. The model has no goal input. Goals for the planning check are later
observed frames of the same recording.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from .calibration import forecast, prepare
from .charts import key
from .delta import Delta, history
from .features import SETTINGS, checksum
from .fit_delta import CHARTS, load_chart, loss
from .slope import margin, penalties, perturb, response_curve

ROOT = Path("../../scratch/slope")
DELTA = Path("../../models/paar-delta")
SEED = 43502971
BATCH = 1024
EPOCHS = 24
# Penalty on inconsistent directional predictions. Same schedule and initialization.
CANDIDATES = {"continued": 0.0, "slope": 0.7}
NAMES = ("fit", "position_order", "anchor", "wrong", "shortfall")


def initial(wm, folder, name):
    chart, receipt = load_chart(key(wm), CHARTS)
    file = folder / f"delta_{key(wm)[:16]}.pt"
    state = torch.load(file, map_location="cpu", weights_only=True)
    if state["encoder"] != key(wm) or state["chart"] != receipt or state["task"] != name:
        raise ValueError("Unpaired initialization")
    net = Delta().cuda().eval()
    net.load_state_dict(state["model"], strict=True)
    return chart, net, receipt, checksum(file)


@torch.no_grad()
def triples(wm, chart, base, coef, z, pv, cmd, curve, seed):
    n, k = cmd.shape[:2]
    planned = perturb(cmd, seed).flatten(0, 1)
    start = z[:, :1].repeat_interleave(3, dim=0)
    current = pv[:, :1].repeat_interleave(3, dim=0)
    y, p = forecast(wm, start, current, planned, coef)
    q = chart(y, p[..., :2])
    path = history(current, p, planned)
    old = base(start, y, q, path)

    def group(v):
        return v.reshape(n, 3, k, -1).transpose(1, 2).flatten(0, 1)

    loc = group(p[..., :2])
    travel = (loc - loc[:, :1]).norm(dim=-1)
    # Use a conservative fraction of the empirical median. Ignore
    # disturbances that leave the observable square.
    visible = ((loc - 256.0).abs() < 238.0).all(-1).all(-1)
    threshold = 0.5 * margin(travel, curve)
    return [group(v) for v in (start.expand_as(y), y, q, path, old)] + [
        z[:, 1:].flatten(0, 1),
        threshold,
        visible,
    ]


def values(net, rows):
    first, y, q, path, old, target, threshold, use = rows
    output = net(first, y, q, path)
    primary = loss(output[:, 0], target, first[:, 0])
    error = (output - target[:, None]).square().mean(-1)
    count = use.float().sum().clamp_min(1.0)
    pair = (penalties(error, threshold) * use).sum() / count
    fixed = (output - old).square().mean()
    separated = use & (threshold[:, -1] > 0.008)
    bad = ((error[:, -1] < error[:, 0]) & separated).float().sum()
    wrong = bad / separated.float().sum().clamp_min(1.0)
    fail = (((error[:, -1] - error[:, 0]) < threshold[:, -1]) & separated).float().sum()
    return torch.stack((primary, pair, fixed, wrong, fail / separated.float().sum().clamp_min(1.0)))


@torch.no_grad()
def metrics(net, table):
    out = values(net, table)
    return {name: float(x) for name, x in zip(NAMES, out)}


def fit(tag, base, table, valid):
    # No dropout. Each candidate in a triple must see identical network weights.
    net = copy.deepcopy(base).eval().requires_grad_(True)
    torch.manual_seed(SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00027, weight_decay=0.02, fused=True)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00002)
    log = []
    for epoch in range(1, EPOCHS + 1):
        total = torch.zeros(len(NAMES), device="cuda")
        for idx in torch.randperm(len(table[0]), device="cuda").split(BATCH):
            metrics_batch = values(net, [a[idx] for a in table])
            objective = (
                metrics_batch[0] + CANDIDATES[tag] * metrics_batch[1] + 0.15 * metrics_batch[2]
            )
            opt.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            total += metrics_batch.detach() * len(idx)
        sch.step()
        if not torch.isfinite(total).all():
            raise ValueError("Nonfinite training")
        report = metrics(net, valid)
        log.append(dict(epoch=epoch, train=(total / len(table[0])).tolist(), validation=report))
        if epoch % 4 == 0 or epoch == 1:
            print(tag, epoch, [round(v, 6) for v in report.values()], flush=True)
    return net.eval().requires_grad_(False), log


def run(folder, out, deltas, setting, preview=False):
    from paarbench.world_model import load_world_model

    torch.set_num_threads(2)
    if preview and out == ROOT:
        raise ValueError("Separate the development check from full runs")
    path = out / setting
    path.mkdir(parents=True, exist_ok=False)
    tic = time.monotonic()
    wm = load_world_model(Path("checkpoints") / setting, device="cuda")
    wm.eval()
    wm.requires_grad_(False)
    chart, base, chart_sha, delta_sha = initial(wm, deltas, setting)
    tr, pv, z, cmd, coef, digest = prepare(folder, setting)
    curve = response_curve(z[tr], pv[tr])
    ids, held = [torch.where(mask)[0] for mask in (tr, ~tr)]
    if preview:
        ids, held = ids[:160], held[:80]

    def batch(i, j, seed):
        return triples(wm, chart, base, coef, z[i, j:], pv[i, j:], cmd[i, j:], curve, seed)

    valid = batch(held, 0, SEED + 927)
    items = [batch(ids, j, SEED + j) for j in range(5)]
    table = [torch.cat(pieces) for pieces in zip(*items)]
    del items
    if not all(t.isfinite().all() for t in table + valid):
        raise ValueError("Invalid model features")
    details = dict(
        task=setting,
        encoder=key(wm),
        chart=chart_sha,
        initial=delta_sha,
        source=digest,
        seed=SEED,
        train=len(ids),
        validation=len(held),
        preview=preview,
        intervals=len(table[0]),
        eligible=int(table[-1].sum()),
        curve=curve,
        reference=metrics(base, valid),
    )
    print(
        setting,
        "training intervals",
        len(table[0]),
        details["reference"],
        round(time.monotonic() - tic, 2),
        flush=True,
    )
    histories = {}
    for tag, weight in CANDIDATES.items():
        net, log = fit(tag, base, table, valid)
        f = path / f"{tag}_{key(wm)[:16]}.pt"
        with f.open("xb") as fp:
            torch.save(
                dict(
                    tag=tag,
                    weight=weight,
                    model={k: v.cpu() for k, v in net.state_dict().items()},
                    **details,
                ),
                fp,
            )
        histories[tag] = dict(weight=weight, sha256=checksum(f), history=log)
        print(tag, checksum(f), round(time.monotonic() - tic, 2), flush=True)
    with (path / "training.json").open("x") as f:
        json.dump(
            dict(**details, columns=list(NAMES), fits=histories), f, indent=2, allow_nan=False
        )
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path("../../scratch/tokens"))
    cli.add_argument("--out", type=Path, default=ROOT)
    cli.add_argument("--deltas", type=Path, default=DELTA)
    cli.add_argument("--settings", nargs="+", choices=SETTINGS, default=SETTINGS)
    cli.add_argument("--preview", action="store_true")
    opt = cli.parse_args()
    for setting in opt.settings:
        run(opt.folder, opt.out, opt.deltas, setting, opt.preview)
