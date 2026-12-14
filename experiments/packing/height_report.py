"""Recompute all motion estimates from optical inputs, sensor histories and weights."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fiberjepa import attachment, coupling

from . import analysis as stats
from . import coupling_fit as base
from . import height_fit as study
from . import protocol as p
from . import reference


@torch.inference_mode()
def evaluate(rule, mode, seed, lock, source, dev, held):
    stem = base.name(mode, seed)
    old = rule == "initial"
    path = (base.MODEL if old else study.MODEL / rule) / (stem + ".pt")
    log = (base.LOG if old else study.LOG / rule) / (stem + ".json")
    d = json.loads(log.read_text())
    net, info = attachment.load(path, sha256=d["digest"])
    p.check(
        all(d[k] == v for k, v in info.items())
        and info["parameters"] == 3875
        and info["source"] == source
        and d["development"] == held
        and info["seed"] == seed
        and info["mode"] == mode
        and info["steps"] == base.UPDATES
        and info["batch"] == base.BATCH
        and info["module"] == p.digest(coupling.__file__)
        and info["code"] == p.digest((base if old else study).__file__),
        "Changed fit",
    )
    if not old:
        p.check(
            info["lock"] == lock and info["sampler"] == rule and info["groups"] == [563, 1659, 358],
            "Sampler",
        )
    trace = np.array(d["trace"])
    np.testing.assert_equal(trace[:, 0], np.arange(128, base.UPDATES + 1, 128))
    p.check(np.isfinite(trace).all(), "Nonfinite training")
    x, a, n, y = dev
    result = net(x, base.inputs(a, mode), n)
    error = (1000 * (result.pose[:, :3] - y[:, :3])).numpy()
    e = np.linalg.norm(error, axis=1)
    a, b, c = (z.numpy() for z in study.groups(x, y))
    v = d["scores"]["learned"]
    np.testing.assert_allclose(
        [e.mean(), np.median(e), np.quantile(e, 0.95), e.max()],
        [v[k] for k in ("mean_mm", "median_mm", "p95_mm", "max_mm")],
        rtol=1e-4,
        atol=2e-3,
    )
    p.check(
        v["n"] == len(e) == 2532 and int((e <= 10).sum()) == v["within10"], "Changed predictions"
    )
    return dict(
        rule=rule,
        mode=mode,
        seed=seed,
        model=d["digest"],
        log=p.digest(log),
        **v,
        high=int(v["p95_mm"] > 10),
        lower_mm=float(e[a].mean().round(4)),
        level_mm=float(e[b].mean().round(4)),
        raise_mm=float(e[c].mean().round(4)),
        height_mae_mm=float(abs(error[:, 2]).mean().round(4)),
        vertical_mm=float((result.pose[:, 2] - x[:, 2]).abs().mean().mul(1000).round(decimals=4)),
    )


MEASURES = (
    "mean_mm",
    "p95_mm",
    "within10",
    "high",
    "level_mm",
    "lower_mm",
    "raise_mm",
    "height_mae_mm",
)


def totals(rows):
    out = dict(n=len(rows), high_count=sum(r["high"] for r in rows))
    for k in MEASURES:
        values = [r[k] for r in rows]
        out[k] = dict(
            mean=float(np.mean(values)),
            median=float(np.median(values)),
            minimum=min(values),
            maximum=max(values),
        )
    return out


def contrast(left, right):
    n = len(study.SEEDS)
    pairs = list(zip(left, right, strict=True))
    p.check(
        all((x["seed"], x["mode"]) == (y["seed"], y["mode"]) for x, y in pairs),
        "Misaligned conditions",
    )
    out = {}
    for key in MEASURES:
        delta = np.asarray([x[key] - y[key] for x, y in pairs]).reshape(n, -1)
        # Each row is one whole initialization. Never sample individual moves.
        out[key] = stats.uncertainty(delta.mean(1), n)
    return out


def run(write=False):
    torch.set_num_threads(1)
    lock = study.verify()
    _, source = base.dataset("train")
    dev, held = base.dataset("development")
    table = []
    summary = dict(
        lock=lock,
        draws=stats.DRAWS,
        seed=stats.SEED,
        development_counts=list(map(len, study.groups(dev.source, dev.target))),
        models={},
        equal_minus_natural={},
    )
    for rule in ("initial", *study.RULES):
        seeds = study.ORIGINAL if rule == "initial" else study.SEEDS
        rows = [
            evaluate(rule, mode, seed, lock, source, dev, held)
            for seed in seeds
            for mode in base.MODES
        ]
        out = summary["models"][rule] = {"all": totals(rows)}
        for mode in base.MODES:
            out[mode] = totals([r for r in rows if r["mode"] == mode])
        print(
            rule,
            [(k, v["high_count"], round(v["mean_mm"]["mean"], 3)) for k, v in out.items()],
            flush=True,
        )
        table.extend(rows)
    p.check(len({v["model"] for v in table}) == len(table) == 240, "Wrong model coverage")
    for mode in ("all", *base.MODES):
        rows = [r for r in table if mode == "all" or r["mode"] == mode]
        summary["equal_minus_natural"][mode] = contrast(
            [r for r in rows if r["rule"] == "equal"], [r for r in rows if r["rule"] == "natural"]
        )
    path = reference.DIR / "height_results"
    stats.save(path.with_suffix(".csv"), stats.csv_text(table), write)
    summary["fits"] = p.digest(path.with_suffix(".csv"))
    stats.save(path.with_suffix(".json"), summary, write)
    print(summary["equal_minus_natural"]["all"]["high"])


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    run(q.parse_args().write)
