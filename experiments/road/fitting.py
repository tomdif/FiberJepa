"""Develop on six logs and refit the fixed alternatives on all 250 development rows."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from experiments.decision.source import digest
from experiments.decision.study import setup
from experiments.transfer.records import require

from . import cache, model, paths
from .model import MODES

SEEDS = (420883, 42, 3072)
EPOCHS = (6, 12, 24)
WEIGHT = 0.125
CENTER = 1.5
MARGIN = 0.005
VIEWS = ("path", "compact", "main", "basic")
DEV = cache.DOC / "development.json"
POLICIES = ("center", *MODES, *(mode + "_alone" for mode in MODES), "field_12")


def score(n, center, correction=None, *, weight=WEIGHT, central=CENTER, margin=MARGIN):
    delta = (center - n) * central
    if correction is not None:
        delta = delta + correction * weight
    return model.choose(n, delta, 1.0, margin)


def decide(n, center, predictions):
    decisions = {"center": score(n, center)}
    for mode in MODES:
        choices = predictions[mode]
        delta = torch.stack([choices[epoch] for epoch in EPOCHS]).mean(0)
        decisions[mode] = score(n, center, delta)
        decisions[mode + "_alone"] = score(n, center, delta, central=0.0, margin=0.0)
    decisions["field_12"] = score(n, center, predictions["field"][12])
    require(set(decisions) == set(POLICIES), "Methods")
    return {k: decisions[k].numpy().astype(np.int64) for k in POLICIES}


def data(root):
    setup()
    with cache.archive(root) as z:
        a, b = (cache.inputs(z, role) for role in ("fit", "calibration"))
        y = np.concatenate([cache.labels(z, h) for h in (a, b)])
    bank = cache.joint(a, b)
    x, n, w, center = paths.signals(bank.raw)
    local = paths.local({k: bank.raw[k] for k in ("trajectory", "native_score")})
    require(
        all(
            torch.equal(left, right)
            for left, right in zip(local, (x["path"], n, center), strict=True)
        ),
        "Unexpected information",
    )
    return x, n, w, center, y, np.unique(bank.groups, return_inverse=True)[1]


def oof(x, n, w, y, groups, mode, seed, snapshots):
    values = {epoch: torch.full_like(n, torch.nan) for epoch in snapshots}
    for g in np.unique(groups):
        va = groups == g
        tr = ~va
        states, _ = model.train(x[tr], n[tr], y[tr], w[tr], mode, seed, epochs=snapshots)
        for epoch, state in states.items():
            require(torch.isnan(values[epoch][va]).all(), "Reused fold")
            values[epoch][va] = model.predict(state, x[va], n[va])
    require(all(torch.isfinite(v).all() for v in values.values()), "Coverage")
    return values


def dev_record(observed, groups, base, choice):
    index = np.arange(len(groups))
    orig = observed[index, base]
    taken = observed[index, choice]
    change = taken - orig
    d = change[:, 0]
    return dict(
        pdms=round(100 * float(taken[:, 0].mean()), 7),
        changed=int((base != choice).sum()),
        better=int((d > 1e-6).sum()),
        worse=int((d < -1e-6).sum()),
        by_group=[round(100 * float(d[groups == g].mean()), 7) for g in np.unique(groups)],
        new_adverse=[int(v) for v in (change[:, 1:4] < -1.0e-6).sum(0)],
        selected=digest(choice),
    )


def develop(root):
    arrays, n, w, center, obs, groups = data(root)
    native = n.argmax(1).numpy()
    y = torch.tensor(obs[:, :, 0], dtype=torch.float32)

    def record(c):
        return dev_record(obs, groups, native, c)

    rows = {}
    for view in VIEWS:
        for seed in SEEDS if view == "path" else SEEDS[:1]:
            snap = model.SNAPSHOTS if seed == SEEDS[0] else EPOCHS
            fields = {}
            ablate = {}
            for mode in MODES:
                pred = oof(arrays[view], n, w, y, groups, mode, seed, snap)
                fields[mode] = pred
                ablate[mode] = []
                if seed == SEEDS[0]:
                    for epoch, alpha, margin in itertools.product(
                        snap, (0.125, 0.25, 0.5, 1.0), (0.0, 0.005, 0.015)
                    ):
                        c = score(n, center, pred[epoch], weight=alpha, central=0.0, margin=margin)
                        ablate[mode].append([epoch, alpha, margin, record(c.numpy())["pdms"]])
            decisions = decide(n, center, fields)
            tag = view + "_" + str(seed)
            outcomes = {k: record(v) for k, v in decisions.items()}
            rows[tag] = dict(cases=outcomes, standalone_search=ablate)
            print(tag, {k: d["pdms"] for k, d in outcomes.items()}, flush=True)
    return dict(
        n=len(n),
        groups=np.bincount(groups).tolist(),
        native=record(native),
        initial_center=record(center.argmax(1).numpy()),
        rows=rows,
    )


def fit(root, folder):
    arrays, n, w, _, obs, _ = data(root)
    y = torch.tensor(obs[:, :, 0], dtype=torch.float32)
    folder.mkdir(parents=True, exist_ok=False)
    for seed, mode in itertools.product(SEEDS, MODES):
        states, teacher = model.train(arrays["path"], n, y, w, mode, seed, epochs=EPOCHS)
        torch.save(
            dict(states=states, teacher=teacher, mode=mode, seed=seed), folder / f"{mode}_{seed}.pt"
        )


def restore(folder, seed, mode):
    v = torch.load(folder / f"{mode}_{seed}.pt", map_location="cpu", weights_only=True)
    require(v["seed"] == seed and v["mode"] == mode and tuple(v["states"]) == EPOCHS, "Model ID")
    return v


def infer(raw, states):
    x, n, center = paths.local(raw)
    predictions = {
        mode: {epoch: model.predict(state, x, n) for epoch, state in table["states"].items()}
        for mode, table in states.items()
    }
    return decide(n, center, predictions)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("mode", choices=("develop", "fit"))
    c.add_argument("--root", type=Path, default=cache.HOME)
    c.add_argument("--folder", type=Path, default=cache.RUN / "fiber")
    c.add_argument("--write", action="store_true")
    a = c.parse_args()
    if a.mode == "fit":
        fit(a.root, a.folder)
    else:
        doc = json.dumps(develop(a.root), allow_nan=False, separators=(",", ":")) + "\n"
        if a.write:
            with DEV.open("x") as f:
                f.write(doc)
        require(DEV.read_text() == doc, "Different development result")
