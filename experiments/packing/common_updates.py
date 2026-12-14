"""Compare memory updates without letting different predictions change the trajectory."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fiberjepa import coupling

from . import analysis as stats
from . import memory_study as study
from . import object_memory as om
from . import protocol as p
from . import reference, trial, visual
from . import seam_study as src
from . import visual_report as audit
from . import visual_study as raw

SOURCES = ("still1", "checked4", "full4", "intent4")
METHODS = ("still", "intent", "checked", "full")


@torch.inference_mode()
def paths(x):
    scans = x["scan"]
    j = x["selected"][:-1]
    k = np.arange(len(j))
    source = x["estimates"][k, j, :4]
    a = [x["arm"][start : stop + 1] for start, stop in zip(scans[:-1], scans[1:], strict=True)]
    ar = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(y, dtype=torch.float32) for y in a], batch_first=True
    )
    net = om.predictor("full", 0)
    out = net(
        torch.tensor(source, dtype=torch.float32),
        coupling.wrist(ar),
        torch.tensor(list(map(len, a))),
    )
    request = x["intent"][:-1]
    missed = np.diff(x["miss_count"]) > 0
    estimates = dict(
        still=source,
        intent=request,
        checked=np.where(missed[:, None], source, request),
        full=out.pose.numpy(),
    )
    return estimates


def score(x, method, key):
    pred = paths(x)
    sensors = x["selected"][:-1]
    at = np.arange(len(sensors)) + 1
    measured = x["actual"][at, sensors] * 0.1 + visual.ORIGIN
    missed = np.diff(x["miss_count"]) > 0
    hidden = x["estimates"][at, sensors, 4] == 0
    obj = study.WAYS[method][1]
    np.testing.assert_allclose(pred[obj], x["prior"][1:], rtol=0, atol=2e-6)
    err = {k: np.linalg.norm(v[:, :3] - measured, axis=1) * 1000 for k, v in pred.items()}
    rows = []
    for label, mask in (
        ("all", np.ones_like(missed)),
        ("updated", hidden),
        ("missed", missed),
        ("unflagged", ~missed),
    ):
        for choice, e in err.items():
            a = e[mask]
            rows.append(
                dict(
                    **key,
                    source=method,
                    stratum=label,
                    estimate=choice,
                    n=len(a),
                    sum_mm=round(float(a.sum()), 4),
                    over_10=int((a > 10).sum()),
                    over_40=int((a > 40).sum()),
                )
            )
    return rows


def process(n, method):
    data = []
    with study.settings(n):
        for t in range(1, 6):
            for g in p.GROUPS:
                d = src.read(method, g, t)
                _, h, r, _ = src.paths(method, g, t)
                p.check(json.loads(r.read_text()) == src.replay_stamp(d, h), "Missing replay")
                for i, (x, start) in enumerate(
                    zip(raw.unpack(d), trial.identities(d), strict=True)
                ):
                    key = dict(group=g, task=t, index=i, start=start)
                    data.extend(score(x, method, key))
    return data


def summary(table):
    out = {}
    for c in ("all", "updated", "missed", "unflagged"):
        items = out[c] = {}
        for k in METHODS:
            rows = [r for r in table if r["estimate"] == k and r["stratum"] == c]
            p.check(len(rows) == len({r["start"] for r in rows}) == 400, "Episode coverage")
            n = sum(x["n"] for x in rows)
            items[k] = dict(
                n=n,
                mean_mm=audit.rounded(sum(r["sum_mm"] for r in rows) / n) if n else None,
                over_10=sum(r["over_10"] for r in rows),
                over_40=sum(r["over_40"] for r in rows),
            )
    for control in ("still", "intent", "checked"):

        def means(name):
            return np.array(
                [
                    r["sum_mm"] / r["n"]
                    for r in table
                    if r["estimate"] == name and r["stratum"] == "all"
                ]
            )

        out["full_minus_" + control] = stats.uncertainty(means("full") - means(control), 80)
    return out


def run(n, write=False):
    torch.set_num_threads(1)
    out = dict(protocol=study.verify(), draws=stats.DRAWS, seed=stats.SEED, sources={})
    all_rows = []
    for method in SOURCES:
        table = process(n, method)
        result = summary(table)
        print(
            n,
            method,
            [(k, r["mean_mm"], r["over_10"]) for k, r in result["all"].items()],
            flush=True,
        )
        out["sources"][method] = result
        all_rows.extend(table)
    path = reference.DIR / f"updates{n}"
    stats.save(path.with_suffix(".csv"), stats.csv_text(all_rows), write)
    out["episode_totals"] = p.digest(path.with_suffix(".csv"))
    stats.save(path.with_suffix(".json"), out, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("n", type=int, choices=study.SALTS)
    q.add_argument("--write", action="store_true")
    run(**vars(q.parse_args()))
