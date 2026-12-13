"""Compare two estimates of the next contact representation.

One estimate comes directly from the predictor. The other re-encodes
its forecast of the visible pose and motion. Both are available before
issuing the command. A disagreement can signal a difficult transition,
but two equally wrong estimates can agree.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.records import require
from fiber.contour.controller import checkpoint_model
from fiber.pro.model import local

from .choice_data import index, joined
from .swivel_fit import SCANS
from .tournament import BATCH, FILES, FOLDER, GROUPS, TRAIN

H = (1, 3, 6, 9)
COLUMNS = ("echo", "motion", "angle", "error", "latent")
TARGET = Path("benchmarks/tempo/echo/forecast.json")


def discrepancy(code, observed):
    """No L2 normalization. All dimensions use the original model scale."""
    return (code - observed).abs().mean(-1)


def signals(model, frames, u):
    x = frames[:, 0]
    fields = []
    active = torch.zeros(len(x), device=x.device, dtype=torch.bool)
    level = 0.0
    amplitude = 0.0
    angular = 0.0
    for j, cmd in enumerate(u.unbind(1), 1):
        x, z = model.step(x, cmd)
        measured = frames[:, j]
        movement = measured[:, 12:14].norm(dim=-1)
        active = active | (movement > 0.6) | (measured[:, 14].abs() > 0.025)
        check = discrepancy(z, model.code(x))
        level = level + check
        amplitude = amplitude + x[:, 12:14].norm(dim=-1)
        angular = angular + x[:, 14].abs() * 24.5
        if j in H:
            dist = (measured[:, 2:4] - x[:, 2:4]).norm(dim=-1)
            axis = local(measured[:, 4:6], x[:, 4:6])
            angle = torch.atan2(axis[:, 1], axis[:, 0]).abs()
            err = (dist.square() + (angle * 24.5).square()).sqrt()
            latent = discrepancy(z, model.code(measured))
            fields.append(torch.stack((level, amplitude, angular, err, latent, active), 1))
    return torch.stack(fields, 1)


def ranks(values):
    order = values.argsort(kind="stable")
    sorted_values = values[order]
    start = np.flatnonzero(np.r_[True, sorted_values[1:] != sorted_values[:-1]])
    counts = np.diff(np.r_[start, len(values)])
    rank = np.empty(len(values))
    rank[order] = np.repeat(start + 0.5 * (counts - 1), counts)
    return rank


def relationship(x, y):
    """Spearman rank correlation and recall of the largest tenth using a matched flag count."""
    u, v = ranks(x), ranks(y)
    rho = np.corrcoef(u, v)[0, 1] if u.std() > 0 and v.std() > 0 else 0.0
    k = max(len(u) // 10, 1)
    ids = np.argsort(-x, kind="stable")[:k]
    target = np.argsort(-y, kind="stable")[:k]
    return dict(rho=round(float(rho), 6), top=int(len(np.intersect1d(ids, target))), flagged=k)


def describe(values):
    columns = dict(zip(COLUMNS, values[:, :-1].T, strict=True))
    return dict(
        n=len(values),
        means={key: round(float(v.mean()), 7) for key, v in columns.items()},
        quantiles={
            key: np.quantile(v, [0.1, 0.5, 0.9, 0.99]).round(7).tolist()
            for key, v in columns.items()
        },
        ranks={
            field: {
                target: relationship(columns[field], columns[target])
                for target in ("error", "latent")
            }
            for field in ("echo", "motion", "angle")
        },
    )


@torch.no_grad()
def run(folder):
    torch.set_num_threads(3)
    net = checkpoint_model(Path("models") / FILES[0], "cpu").eval()
    digest = index(folder)
    records = []
    for j in range(TRAIN, GROUPS, 8):
        state, _, boxes, actions, _ = joined(folder, j, "cpu", 8)
        observed = torch.cat((state, boxes[:, None].expand(-1, state.shape[1], -1)), -1)
        x = torch.cat([observed[:, s : s + 10] for s in SCANS])
        u = torch.cat([actions[:, s : s + 9] for s in SCANS])
        records.append(signals(net, x, u).numpy())
    outputs = np.concatenate(records).astype(float)
    require(
        outputs.shape == ((GROUPS - TRAIN) * BATCH * len(SCANS), len(H), 6)
        and np.isfinite(outputs).all(),
        "Probe",
    )
    return dict(
        practice=digest,
        measurements={
            str(h): dict(all=describe(v), moving=describe(v[v[:, -1] == 1]))
            for h, v in zip(H, outputs.transpose(1, 0, 2), strict=True)
        },
    )


def validate(record):
    from experiments.transfer.records import read

    source = read(Path("benchmarks/artifacts/tempo-tournament.json"))["files"][
        "data/tempo/tournament/practice.json"
    ]["sha256"]
    require(
        record["practice"] == source and list(record["measurements"]) == list(map(str, H)),
        "Validation data",
    )
    control = read(Path("benchmarks/tempo/swivel/fits.json"))["pivot"]["base"]
    for h, sets in record["measurements"].items():
        for tag, d in sets.items():
            n = d["n"]
            require(n == control[h]["motion" if tag == "moving" else "all"]["n"], "Size")
            require(list(d["means"]) == list(d["quantiles"]) == list(COLUMNS), "Fields")
            for name, q in d["quantiles"].items():
                require(
                    len(q) == 4 and d["means"][name] >= 0 and q == sorted(q) and q[0] >= 0,
                    "Quantiles",
                )
            require(list(d["ranks"]) == list(COLUMNS[:3]), "Predictors")
            for row in d["ranks"].values():
                require(list(row) == list(COLUMNS[3:]), "Targets")
                for metric in row.values():
                    require(
                        -1 <= metric["rho"] <= 1
                        and 0 <= metric["top"] <= metric["flagged"] == n // 10,
                        "Ranks",
                    )
        v = sets["moving"]
        print(
            h,
            v["n"],
            v["quantiles"]["echo"],
            [(k, r["error"]["rho"], r["error"]["top"]) for k, r in v["ranks"].items()],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=FOLDER)
    cli.add_argument("--out", type=Path, default=TARGET)
    cli.add_argument("--generate", action="store_true")
    args = cli.parse_args()
    if args.generate:
        record = run(args.folder)
        validate(record)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x") as f:
            json.dump(record, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        validate(json.loads(args.out.read_text()))
