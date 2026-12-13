"""Rebuild scores for alternate plans without running the neural networks.

The compact table contains the underlying paired totals at each grip,
horizon, outline and fit. Use --raw to verify every pose and recompute it.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.slip.collect import FRICTION
from experiments.tempo.tournament import LANES
from experiments.transfer.records import read, require, sha

from .cache import SPLITS, TIMES, R
from .effect import TREATMENTS
from .fit import FITS
from .model import ARMS
from .replay import BASELINES, ROOT
from .score import BINS, read_result, roster, summarize

DOC = Path("benchmarks/slip/counter")
BUNDLES = Path("benchmarks/artifacts")
NAMES = (*BASELINES, *ARMS, *TREATMENTS)
POINTS = (
    "pairs",
    "visual",
    "pose",
    "xy",
    "degrees",
    "choices",
    "possible",
    "won",
    "regret",
    "miss",
    "recoverable",
    "rescued",
    "expected",
    *(f"{prefix}_{k}" for k in BINS for prefix in ("n", "err")),
)
LEARNED = ("mse", "gate0", "gate1", "gate2")
FIELDS = ("arm", "fit", "group", "grip", "t", *POINTS, *LEARNED)
INTEGER = {
    "pairs",
    "choices",
    "possible",
    "won",
    "miss",
    "recoverable",
    "rescued",
    *("n_" + k for k in BINS),
}
SHARED = ("pairs", "choices", "possible", "miss", "recoverable", *("n_" + k for k in BINS))
DRAWS = 60000
SEED = 7410256
# All contrasts are oriented to give positive gains for improvements.
# The error contrasts are percent reductions relative to the named control.
PRIMARY = (
    ("joint", "memory", "error", 10.0),
    ("joint", "carry", "error", 0.0),
    ("joint", "memory", "success", 0.0),
    ("joint", "motion", "success", 0.0),
    ("sector", "total", "error", 0.0),
    ("relative_code", "absolute", "success", 0.0),
)


def fits(split, name):
    if name in BASELINES:
        return ("shared",)
    return (0,) if split == "dev" else FITS


def files(split):
    tags = ["dev"] if split == "dev" else [str(s) for s in FITS]
    return {k: v for tag in tags for k, v in read(BUNDLES / f"counter-{tag}.json")["files"].items()}


def key(split, arm, seed, j, mu, h):
    require(j in SPLITS[split] and seed in fits(split, arm), "Outside split")
    return tuple(map(str, (arm, seed, j, mu, h)))


def export(split, root):
    checks = files(split)
    for path, spec in checks.items():
        local = root / Path(path).relative_to(ROOT)
        require(sha(local) == spec["sha256"], f"Wrong forecast {path}")
    for bundle, prefix in (
        ("slip-practice", "data/slip"),
        ("tempo-tournament", "data/tempo/tournament"),
        ("counter-sectors", "data/sector"),
    ):
        original = read(BUNDLES / (bundle + ".json"))["files"]
        for j in SPLITS[split]:
            p = f"{prefix}/set{j:04d}.npz"
            require(sha(p) == original[p]["sha256"], "Practice group changed")
    cfg = read(root / split / "settings.json")
    require(
        cfg["groups"] == list(SPLITS[split]) and cfg["times"] == list(TIMES), "Forecast assignment"
    )
    require(cfg["source"] == sha(Path(__file__).with_name("replay.py")), "Inference code")
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(FIELDS)
    spec = roster(SPLITS[split])
    for name in NAMES:
        for seed in fits(split, name):
            cell = name if name in BASELINES else f"{name}_{seed}"
            result = read_result(root / split / cell, spec)
            record, _ = summarize(spec, result)
            require(
                set(record) == set(POINTS if name in BASELINES else (*POINTS, *LEARNED)),
                "Unrecognized quantity",
            )
            for a, group in enumerate(SPLITS[split]):
                for b, mu in enumerate(FRICTION):
                    for c, h in enumerate(TIMES):
                        row = list(key(split, name, seed, group, mu, h))
                        for k in (*POINTS, *LEARNED):
                            if k not in record:
                                row.append("")
                            else:
                                v = record[k][a, b, c]
                                row.append(str(int(v)) if k in INTEGER else f"{v:.7f}")
                        w.writerow(row)
            print("Checked", split, cell, flush=True)
    return out.getvalue()


def validate(data):
    shared = data[BASELINES[0]]
    for name, item in data.items():
        for k in SHARED:
            require(np.all(item[k] == shared[k][0]), "Different panels")
        require(
            all(np.isfinite(v).all() and (v >= 0).all() for v in item.values()), "Invalid metric"
        )
        for k in INTEGER:
            require(np.array_equal(item[k], item[k].astype(int)), "Invalid count")
        require(np.all(sum(item["n_" + k] for k in BINS) == item["pairs"]), "Contact strata")
        require(
            np.allclose(sum(item["err_" + k] for k in BINS), item["pose"], atol=4e-7, rtol=0),
            "Stratum error",
        )
        for small, big in (
            ("won", "possible"),
            ("possible", "choices"),
            ("miss", "choices"),
            ("rescued", "won"),
            ("rescued", "recoverable"),
            ("recoverable", "possible"),
            ("recoverable", "miss"),
            ("choices", "pairs"),
            ("expected", "possible"),
        ):
            require((item[small] <= item[big]).all(), "Impossible " + small)
        require((item["pairs"] <= LANES * R * (R - 1)).all(), "Too many pairs")
        require((item["choices"] <= LANES * R).all(), "Too many choices")
        if name not in BASELINES:
            for k in LEARNED[1:]:
                require((item[k] <= item["pairs"]).all(), "Invalid gate")


def decode(split, raw):
    reader = csv.reader(io.StringIO(raw))
    require(next(reader) == list(FIELDS), "Wrong columns")
    data = {}
    for name in NAMES:
        columns = POINTS if name in BASELINES else (*POINTS, *LEARNED)
        shape = (
            len(fits(split, name)),
            len(SPLITS[split]),
            len(FRICTION),
            len(TIMES),
            len(columns),
        )
        entries = []
        for seed in fits(split, name):
            for j in SPLITS[split]:
                for mu in FRICTION:
                    for t in TIMES:
                        r = next(reader)
                        require(
                            len(r) == len(FIELDS)
                            and tuple(r[:5]) == key(split, name, seed, j, mu, t),
                            "Different cells",
                        )
                        require(not any(r[5 + len(columns) :]), "Unexpected value")
                        entries.append(r[5 : 5 + len(columns)])
        values = np.asarray(entries, dtype=float).reshape(shape)
        data[name] = dict(zip(columns, np.moveaxis(values, -1, 0), strict=True))
    require(next(reader, None) is None, "Extra cells")
    validate(data)
    return data


def rounded(x):
    return None if not np.isfinite(x) else round(float(x), 7)


def point(x):
    """Summed counts across groups, averaged over fits to retain a common denominator."""

    def rate(k, denom="pairs", scale=1.0):
        return rounded(scale * x[k] / x[denom]) if x[denom] else None

    return dict(
        pairs=int(x["pairs"]),
        error=rate("pose"),
        visual=rate("visual"),
        xy=rate("xy"),
        degrees=rate("degrees"),
        choices=int(x["choices"]),
        possible=int(x["possible"]),
        expected=rounded(x["expected"]),
        won=rounded(x["won"]),
        success_pct=rate("won", "choices", 100),
        regret=rate("regret", "choices"),
        failed_witness=int(x["miss"]),
        recoverable=int(x["recoverable"]),
        rescued=rounded(x["rescued"]),
        recoverable_pct=rate("rescued", "recoverable", 100),
        contact={k: [int(x["n_" + k]), rate("err_" + k, "n_" + k)] for k in BINS},
        **({k: rate(k) for k in LEARNED} if "mse" in x else {}),
    )


def describe(split, data):
    report = {}
    for name, x in data.items():
        mean = {k: y.mean(axis=0).sum(axis=0) for k, y in x.items()}
        report[name] = dict(
            pooled={
                str(t): point({k: y[:, i].sum() for k, y in mean.items()})
                for i, t in enumerate(TIMES)
            },
            grip_21={
                str(mu): point({k: y[i, -1] for k, y in mean.items()})
                for i, mu in enumerate(FRICTION)
            },
            fit_21={
                str(seed): point({k: y[i, ..., -1].sum() for k, y in x.items()})
                for i, seed in enumerate(fits(split, name))
            },
        )
    return report


def compare(groups, n_draws=DRAWS, seed=SEED):
    n = len(SPLITS["extension"])
    indices = np.random.Generator(np.random.PCG64(seed)).integers(n, size=(n_draws, n))
    alpha = 0.05 / (2 * len(PRIMARY))
    rows = []
    for name, control, metric, margin in PRIMARY:

        def totals(arm, key):
            return groups[arm][key][..., -1].sum(axis=-1).mean(axis=0)

        if metric == "success":
            delta = totals(name, "won") - totals(control, "won")
            weight = totals(name, "choices")
        else:
            weight = totals(control, "pose")
            delta = weight - totals(name, "pose")
        require(delta.shape == (n,) and np.all(weight > 0), "Paired unit")
        draws = 100 * delta[indices].sum(axis=1) / weight[indices].sum(axis=1)
        interval = np.quantile(draws, [alpha, 1 - alpha])
        rows.append(
            dict(
                model=name,
                control=control,
                metric=metric,
                threshold=margin,
                gain=rounded(100 * delta.sum() / weight.sum()),
                interval=[rounded(z) for z in interval],
                passes=bool(interval[0] > margin),
                better=int((delta > 0).sum()),
                same=int((delta == 0).sum()),
                worse=int((delta < 0).sum()),
            )
        )
    return dict(draws=n_draws, seed=seed, two_sided_pct=rounded(100 * (1 - 2 * alpha)), tests=rows)


def run(split, raw=False, dest=None, root=ROOT):
    require(not dest or raw, "Rebuild only from raw files")
    prefix = "development" if split == "dev" else "extension"
    name = prefix + ".csv"
    csv_text = export(split, root) if raw else (DOC / name).read_text()
    data = decode(split, csv_text)
    report = dict(
        groups=list(SPLITS[split]),
        grips=list(FRICTION),
        horizons=list(TIMES),
        arms=describe(split, data),
    )
    if split != "dev":
        report["comparison"] = compare(data)
    for file, value in (
        (name, csv_text),
        (prefix + ".json", json.dumps(report, indent=2, allow_nan=False) + "\n"),
    ):
        if dest:
            dest.mkdir(exist_ok=True, parents=True)
            with (dest / file).open("x") as f:
                f.write(value)
        else:
            require((DOC / file).read_text() == value, "Rebuild differs for " + file)
    if split != "dev":
        for r in report["comparison"]["tests"]:
            print(r["model"], r["control"], r["metric"], r["gain"], r["interval"], r["passes"])
    print(split, len(data), "methods", len(SPLITS[split]), "groups")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=["dev", "extension"])
    cli.add_argument("--raw", action="store_true")
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--dest", type=Path)
    run(**vars(cli.parse_args()))
