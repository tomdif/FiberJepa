"""Blind eight-step transfer. Use two executed actions and the latest hand observation.

No cube position or choice, target site, prior simulator pose or goal is
available to the shared predictor. Compare against the separately archived
forecasts of the specialist with its extra inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.multimodal import motor_data as bank
from experiments.multimodal import motor_lock as lock
from fiber.multimodal import load_checkpoint

from . import analysis as stats
from . import (
    chunk,
    forecast,
    kinetic,
    trial,
)
from . import chunk_study as study
from . import protocol as p

OUT = lock.PAPER / "scores/motor"
B = chunk.SIZE
POLICIES = ("fir", "fiber")
MEASURES = ("wrist_mm", "yaw_deg", "jaw")
SEEDS = lock.SEEDS


def bursts(x, u, end):
    n, tail = divmod(len(u), B)
    p.check(n > 0 and len(x) == n + int(tail > 0), "Wrong boundary")
    old = np.vstack((np.zeros((bank.PAST, 5), np.float32), u))
    prev = old[np.arange(n)[:, None] * B + np.arange(bank.PAST)]
    y = np.concatenate((x[1:, :19], end[None, :19]))[:n]
    return x[:n, :19], prev, u[: n * B].reshape(n, B, -1), y


def normalize(bundle, observation, previous, plan):
    state, seen, touch = kinetic.fields(observation)
    cal = bundle.calibration["cube"]
    x = cal.normalize("state", state)
    t = cal.normalize("touch", touch)
    obs, raw = bank.features(bundle.model, x, seen, t, previous, plan)
    return obs, raw, x


def score(v, y):
    diff = (v.double() - y.double())[:, :5]
    a = diff[:, 3]
    turn = torch.atan2(a.sin(), a.cos()).abs().rad2deg()
    return torch.stack((diff[:, :3].norm(dim=1) * 1000, turn, diff[:, 4].abs() * 3), -1).numpy()


@torch.inference_mode()
def losses(bundle, nets, x, old, plan, y):
    cal = bundle.calibration["cube"]
    u = torch.from_numpy(plan)
    obs, raw, start = normalize(bundle, x, torch.from_numpy(old), u)
    ground = kinetic.fields(y)[0]

    def compare(v):
        return score(cal.native("state", start + v[:, :12]), ground)

    err = dict(parent=compare(raw))
    for label, net in nets.items():
        err[label] = compare(net(obs, u).change[:, -1])
    for mode in ("joint", "numeric", "physical"):
        err[mode] = np.mean([err[f"response_{mode}_s{s}"] for s in SEEDS], axis=0)
    return err


def rows(key, bundle, nets, ref):
    m, n, g, t = key
    d, h = study.read(key)
    _, rec, proof = study.paths(*key)
    p.check(json.loads(proof.read_text()) == study.stamp(d, rec), "Missing replay")
    parts = [
        bursts(*e)
        for e in zip(
            trial.split_arrays(d, "inputs", "queries"),
            trial.split_arrays(d, "actions", "length"),
            d["end"],
            strict=True,
        )
    ]
    arrays = tuple(np.concatenate(z) for z in zip(*parts, strict=True))
    pieces = [
        losses(bundle, nets, *(v[i : i + 512] for v in arrays))
        for i in range(0, len(arrays[0]), 512)
    ]
    counts = d["length"] // B
    p.check((counts > 0).all() and counts.sum() == len(arrays[0]), "Missing complete bursts")

    def reduce(metric):
        values = np.concatenate([r[metric] for r in pieces])
        return np.add.reduceat(values, np.r_[0, counts.cumsum()[:-1]], axis=0) / counts[:, None]

    summary = {k: reduce(k) for k in pieces[0]}
    cohort = []
    for j, count in enumerate(counts):
        base = ref[m, int(d["seed"][j])]
        row = dict(
            policy=m,
            cubes=n,
            task=t,
            group=g,
            index=j,
            reset=int(d["seed"][j]),
            steps=int(d["length"][j]),
            bursts=int(count),
            solved=int(d["solved"][j]),
        )
        p.check(all(str(v) == base[k] for k, v in row.items()), "Wrong inputs for specialist")
        for label, a in summary.items():
            for k, w in zip(MEASURES, a[j], strict=True):
                row[f"{label}_{k}"] = round(float(w), 7)
        for label in ("hold", "gain", "fir", "state", "fiber"):
            for k in MEASURES:
                row[f"{label}_{k}"] = float(base[f"{label}_{k}"])
        cohort.append(row)
    return cohort, h["data"]


def aggregate(data):
    tasks = np.asarray([r["task"] for r in data])
    count = len(tasks)
    p.check(count in (320, 400) and len({r["reset"] for r in data}) == count, "Bad cohort")
    np.testing.assert_array_equal(tasks, np.repeat(np.arange(6 - count // 80, 6), 80))
    out = dict(
        n=count, solved=sum(r["solved"] for r in data), bursts=sum(r["bursts"] for r in data)
    )
    for measure in MEASURES:
        scores = {
            k.removesuffix("_" + measure): np.asarray([r[k] for r in data])
            for k in data[0]
            if k.endswith("_" + measure)
        }
        comparisons = {
            label: stats.uncertainty(scores[label] - scores["joint"], 80)
            for label in ("parent", "numeric", "physical", "fiber", "fir")
        }
        out[measure] = dict(
            mean={k: float(v.mean()) for k, v in scores.items()}, minus_joint=comparisons
        )
    return out


def run(n, write=False):
    torch.set_num_threads(1)
    registry = json.loads(lock.LOCK.read_text())
    bundle = load_checkpoint(bank.FILE, sha256=bank.PARENT)
    nets = {k: lock.load(k, registry["models"][k]["sha256"])[0] for k in lock.NAMES}
    src = forecast.OUT / f"cube{n}.csv"
    fixed = json.loads(src.with_suffix(".json").read_text())
    p.check(p.digest(src) == fixed["ledger"] and study.verify() == fixed["study"], "Altered input")
    with src.open() as f:
        comparison = {(r["policy"], int(r["reset"])): r for r in csv.DictReader(f)}
    records = []
    sources = {}
    for label in POLICIES:
        stamps = []
        for t in range(1, 6):
            for g in p.GROUPS:
                block, sha = rows((label, n, g, t), bundle, nets, comparison)
                records.extend(block)
                stamps.append(sha)
            print(label, n, t, len(records), flush=True)
        sources[label] = stamps
    base = OUT / f"transfer{n}.csv"
    if write:
        stats.save(base, stats.csv_text(records), True)
    frozen = forecast.read_rows(base, records)
    info = dict(
        cubes=n,
        models=p.digest(lock.LOCK),
        reference=p.digest(src),
        forecaster=p.digest(Path(__file__)),
        input=p.digest(Path(kinetic.__file__)),
        csv=p.digest(base),
        draws=stats.DRAWS,
        seed=stats.SEED,
        sources=sources,
        policies={},
    )
    for label in POLICIES:
        part = [r for r in frozen if r["policy"] == label]
        info["policies"][label] = dict(all=aggregate(part), tasks2to5=aggregate(part[80:]))
    if n == 16:
        info["primary"] = info["policies"]["fir"]["tasks2to5"]["wrist_mm"]["minus_joint"]["parent"]
        print("Primary", info["primary"])
    stats.save(base.with_suffix(".json"), info, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("sizes", nargs="+", choices=study.SIZES, type=int)
    q.add_argument("--write", action="store_true")
    a = q.parse_args()
    for size in a.sizes:
        run(size, a.write)
