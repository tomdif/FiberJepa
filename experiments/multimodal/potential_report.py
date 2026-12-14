"""Audit all learned command charts on the previously scored radial development bank."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import torch

from . import consequence_report as cr
from . import integral_eval as integral
from . import location_eval as locations
from . import moment_eval as moments
from . import potential_eval as potential
from . import transverse_eval as transverse
from .download import digest
from .robot_data import ensure

r = cr.r
FAMILIES = dict(
    pooled=potential, grid=moments, multi=locations, linear=integral, correction=transverse
)
METHODS = tuple(tag + "/" + mode for tag, ev in FAMILIES.items() for mode in ev.train.MODES)
PANELS = (*r.PANELS, "other_text")
NAMES = tuple(cr.NAMES[:3])
TRIALS = (
    ("pooled/linked", "pooled/direct"),
    ("pooled/linked", "pooled/old_words"),
    ("pooled/linked", "pooled/motion"),
    ("pooled/linked", "pooled/language"),
    ("grid/spatial", "pooled/linked"),
    ("grid/spatial", "grid/scrambled"),
    ("grid/spatial", "grid/motion"),
    ("multi/detail", "grid/spatial"),
    ("multi/balanced", "multi/detail"),
    ("multi/detail", "multi/motion"),
    ("linear/linked", "linear/permuted"),
    ("linear/linked", "linear/frozen"),
    ("correction/full", "linear/raw"),
    ("correction/full", "correction/plain"),
    ("correction/full", "correction/direct"),
    ("correction/full", "correction/shuffled"),
    ("correction/full", "multi/balanced"),
    ("correction/full", "pooled/linked"),
)


def validate(name, base, checkpoint):
    reference = r.ev.ROOT / "out" / (name + ".npz")
    code = digest(r.ev.source.INDEX)
    features = defaultdict(list)
    logs = {}
    for family, ev in FAMILIES.items():
        for mode in ev.train.MODES:
            tag = family + "/" + mode
            stem = name + "_" + mode
            model = ev.train.MODELS / (stem + (".npz" if ev is integral else ".pt"))
            train = ev.train.ROOT / "train" / (stem + ".json")
            path = ev.DEST / (stem + ".npz")
            record = json.loads(train.read_text())
            meta = json.loads(path.with_suffix(".json").read_text())
            ensure(
                meta
                == dict(
                    file=digest(path),
                    spec=digest(train),
                    chart=digest(model),
                    code=digest(ev.__file__),
                    base=checkpoint,
                    reference=digest(reference),
                    data=code,
                )
                and record["model"] == meta["chart"],
                "Model or prediction changed " + tag,
            )
            active = ev.train.load(name, mode)
            work = record["spec"]
            spec = (
                ev.train.setting
                if ev is potential
                else ev.train.settings
                if ev is not integral
                else ev.train.setting
            )(name, mode)
            ensure(work == spec, "Changed settings")
            trace = record["trace"]
            if ev is integral:
                values = np.array(trace)
                ensure(
                    len(values) == work["steps"] and (np.diff(values[:, 0]) <= 1e-9).all(),
                    "Bad solver",
                )
                size = active.numel()
                if mode == "raw":
                    ensure(not torch.count_nonzero(active[:-10]), "Raw-only baseline")
                if mode == "frozen":
                    ensure(not torch.count_nonzero(active[-10:-1]), "Missing frozen-only control")
            else:
                ensure(
                    [v["step"] for v in trace] == list(range(256, work["steps"] + 1, 256)),
                    "Missing steps",
                )
                values = np.array([v["mean"] + [v["peak"]] for v in trace])
                size = sum(x.numel() for x in active.parameters())
                ensure(
                    record["n_voice"] == (12138 if mode == "old_words" else 30963),
                    "Different speech pool",
                )
                ensure(
                    all(torch.isfinite(v).all() for v in active.state_dict().values()),
                    "Bad parameters",
                )
                if ev is transverse:
                    ensure(
                        record["fold_error"] < 1e-4 and record["fixed"] == 20, "Projection error"
                    )
                    b = integral.train.load(name, "raw")[-10:].float()
                    torch.testing.assert_close(
                        active.base, b * 0 if mode == "no_base" else b, atol=0, rtol=0
                    )
            ensure(np.isfinite(values).all() and size == record["parameters"], "Invalid fit")
            c = record["cache"]
            while "parent" in c:
                c = c["parent"]
            ensure(
                c["model"] == checkpoint
                and c["external"] == code
                and c["n_images"] == 34274
                and c["n_commands"] == 31202
                and c["n_extra"] == 16384
                and c["gsc"] == 12138
                and c["external_clips"] == 18825,
                "Unexpected training bank",
            )
            d = r.read(path)
            ensure(tuple(d) == potential.SOURCES, "Different observations")
            for k, v in d.items():
                shape = (
                    (len(base["label"]), 2)
                    if k == "voice"
                    else (
                        (4, 2)
                        if k in ("text", "other_text")
                        else (
                            (r.world.COUNT, r.world.SIZE, 2)
                            if k == "picture"
                            else (r.world.SIZE, 2)
                        )
                    )
                )
                ensure(v.shape == shape and np.isfinite(v).all(), "Wrong observation " + k)
                if k in ("straight", "left_curve", "right_curve"):
                    v = np.broadcast_to(v[None], (r.world.COUNT, *v.shape))
                features[k].append(v)
            logs[tag] = dict(
                weights=meta["chart"],
                train=meta["spec"],
                pilot=meta["file"],
                coefficients=size,
                fixed=record.get("fixed", 0),
                scales=record.get("scales", {}),
            )
    return {k: np.stack(v, -2) for k, v in features.items()}, logs


def run(write=False):
    spec = r.fit.verify()
    w = r.world.read()
    base = {k: r.validate(k, w, spec) for k in NAMES}
    views = {}
    logs = {}
    for name in NAMES:
        views[name], logs[name] = validate(name, base[name], spec["parameters"][name]["checkpoint"])
        print(name, len(logs[name]), "fits verified", flush=True)
    result = dict(
        methods=METHODS,
        models=NAMES,
        draws=cr.DRAWS,
        sizes={},
        lock=digest(r.fit.LOCK),
        receipts=logs,
    )
    table = []
    for n in r.SIZES:
        scores = {k: cr.measure(w, base[k], views[k], n, PANELS) for k in NAMES}
        parts = {}
        for j, tag in enumerate(PANELS):
            rows = [scores[k][tag] for k in NAMES]
            avg = cr.pooled(rows, METHODS, TRIALS, 548607 + n * 100 + j)
            parts[tag] = dict(average=avg, models={k: cr.summary(scores[k][tag]) for k in NAMES})
            for i, mode in enumerate(METHODS):
                table.append(
                    dict(
                        choices=n,
                        input=tag,
                        method=mode,
                        rate=avg["rates"][i],
                        angle=avg["angle"][i],
                        **{k: parts[tag]["models"][k]["rates"][i] for k in NAMES},
                    )
                )
            cols = (
                "pooled/linked",
                "grid/spatial",
                "multi/balanced",
                "linear/raw",
                "correction/full",
                "correction/plain",
                "correction/direct",
            )
            print(
                n,
                tag,
                np.round([100 * avg["rates"][METHODS.index(k)] for k in cols], 2),
                flush=True,
            )
        result["sizes"][str(n)] = parts
    r.tables.setfile(cr.PATH / "potential.csv", r.tables.csv_text(table), write)
    r.tables.setfile(cr.PATH / "potential.json", result, write)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
