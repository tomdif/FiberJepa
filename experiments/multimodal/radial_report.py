"""Audit a fixed continuous readout on new voices, picture goals and curved paths."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from . import compass, tables
from . import harmonic_report as previous
from . import invariant_report as ir
from . import radial_eval as ev
from .download import digest
from .robot_data import ensure

world = ev.world
fit = ev.fit
read = previous.pr.read
unit = previous.pr.unit
RULES = ("mixture", "first", "paired", "direct", "physical", "nearest", "snap", "routed", "known")
SPEECH = ("new", "all", "aliases", "aliases_new")
PANELS = (*SPEECH, *ev.SENSORS[1:])
SIZES = (16, 32)
SEED = 17472477
DRAWS = 20000
AXES = world.room.AXES.astype(float)
FOLDER = previous.tr.FOLDER


def validate(name, inp, spec):
    path = ev.ROOT / "out" / (name + ".npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    ensure(
        meta["lock"] == digest(fit.LOCK)
        and meta["file"] == digest(path)
        and meta["model"] == spec["parameters"][name]["checkpoint"]
        and tuple(meta["inputs"]) == ev.SENSORS,
        "Wrong forecasts",
    )
    d = read(path)
    src = json.loads(ev.source.INDEX.read_text())["dev"]
    count = sum(src["counts"][:8])
    ensure(
        d["voice"].shape == (count, 14)
        and d["text"].shape == (world.COUNT, 4, 14)
        and d["candidate"].shape == (world.COUNT, world.SIZE, 2)
        and d["scale"].shape == (2,)
        and d["scale"].min() > 0
        and all(d[k].shape == (world.COUNT, world.SIZE, 14) for k in ev.SENSORS[2:]),
        "Missing inputs",
    )
    np.testing.assert_array_equal(np.bincount(d["label"]), src["counts"][:8])
    np.testing.assert_array_equal(
        np.bincount(d["label"][d["repeated"]]), src["previous_counts"][:8]
    )
    np.testing.assert_array_equal(d["scene"], fit.scenes(count))
    ensure(
        d["group"].shape == d["scene"].shape
        and len(set(d["group"][d["repeated"]]) & set(d["group"][~d["repeated"]])) == 0,
        "Wrong speaker marking",
    )
    np.testing.assert_allclose(d["straight"][..., 10:12], d["candidate"] * d["scale"], atol=1e-9)
    np.testing.assert_array_equal(d["text"][..., -2:], np.broadcast_to(AXES, (world.COUNT, 4, 2)))
    for k, tag in enumerate(ev.SENSORS[2:5]):
        np.testing.assert_allclose(
            d[tag][..., -2:],
            np.broadcast_to(inp["plan"][k].mean(1), (world.COUNT, world.SIZE, 2)),
            atol=1e-6,
        )
    return d


def panel(d, k, n):
    if k in SPEECH:
        alias = k.startswith("aliases")
        m = (d["label"] >= 4) == alias
        if k in ("new", "aliases_new"):
            m &= ~d["repeated"]
        labels = d["label"][m] % 4
        ids = previous.old.INDEX[labels] * (n // 16)
        return d["voice"][m], ids, d["scene"][m], d["group"][m]
    if k == "text":
        y = d[k]
        ids = previous.old.INDEX * (n // 16)
    else:
        ids = np.arange(1, n, 2)
        y = d[k][:, ids * (world.SIZE // n)]
    pos = np.arange(len(y)).repeat(len(ids))
    return y.reshape(-1, 14), np.tile(ids, len(y)), pos, pos


def predictions(raw, rule, known):
    first = raw[:, :2]
    d2 = raw[:, 2:6]
    ensure(d2.min() >= 0, "Invalid distance")
    weights = rule.mixture(torch.as_tensor(d2)).numpy()
    combined = weights[:, :1] * first + weights[:, 1:] @ AXES
    np.testing.assert_allclose(
        combined,
        rule.combine(torch.as_tensor(first), torch.as_tensor(d2)).numpy(),
        atol=1e-11,
        rtol=0,
    )
    nearest = AXES[d2.argmin(-1)]
    snap = AXES[(first @ AXES.T).argmax(-1)]
    return np.stack(
        [
            combined,
            first,
            raw[:, 6:8],
            raw[:, 8:10],
            raw[:, 10:12],
            nearest,
            snap,
            raw[:, 12:14],
            known,
        ],
        1,
    ), weights[:, 0]


def evaluate(v, ids, scene, candidate, hit):
    """Apply rotations and choose by distance to the median projected radius."""
    n = candidate.shape[1]
    base = unit(world.headings()[:: world.SIZE // n].astype(float))
    rotation = np.stack((base, np.column_stack((-base[:, 1], base[:, 0]))), 1)
    scores = []
    for j in range(0, len(v), 128):
        s = slice(j, j + 128)
        idx = scene[s]
        goal = (ids[s, None] + np.arange(n)) % n
        directions = np.einsum("bmi,tij->btmj", v[s], rotation)
        selections = previous.select(directions, candidate[idx], np.ones(2))["median"]
        scores.append(np.take_along_axis(hit[idx[:, None], goal], selections, -1))
    hit_by_turn = np.concatenate(scores)
    err = np.einsum("bmi,bi->bm", unit(v), base[ids]).clip(-1, 1)
    angle = np.rad2deg(np.arccos(err))
    return dict(
        angle=angle,
        score=hit_by_turn[:, np.arange(n) % (n // 4) != 0].mean(1),
        hits=hit_by_turn.sum(0),
    )


def measures(name, d, w, n):
    perm, hit = world.trials(w, n)
    candidate = d["candidate"][np.arange(world.COUNT)[:, None], perm] * d["scale"]
    rule = fit.fit(name)
    rows = {}
    for k in PANELS:
        x, i, scene, group = panel(d, k, n)
        v, fraction = predictions(x, rule, world.headings()[i * (world.SIZE // n)])
        m = evaluate(v, i, scene, candidate, hit)
        rows[k] = dict(**m, global_weight=fraction, group=group, source=i)
    return rows


def summarize(row, n):
    score = row["score"]
    return dict(
        count=len(score),
        groups=len(np.unique(row["group"])),
        total=int(len(score) * n * 3 // 4),
        rates=score.mean(0).tolist(),
        angle=row["angle"].mean(0).tolist(),
        all_turns=row["hits"].tolist(),
        mean_global=float(row["global_weight"].mean()),
        prefer_global=float((row["global_weight"] > 0.5).mean()),
        by_heading={
            str(j): dict(
                count=int((row["source"] == j).sum()),
                rates=score[row["source"] == j].mean(0).tolist(),
            )
            for j in np.unique(row["source"])
        },
    )


def average(rows, n, seed):
    for d in rows:
        for k in ("group", "source"):
            np.testing.assert_array_equal(d[k], rows[0][k])
    data = {
        k: np.mean([d[k] for d in rows], 0) for k in ("angle", "hits", "score", "global_weight")
    }
    data.update(group=rows[0]["group"], source=rows[0]["source"])
    rates = data["score"]
    comps = {"mixture": rates[:, 0]}
    for j, k in enumerate(RULES[1:], 1):
        comps["vs_" + k] = rates[:, 0] - rates[:, j]
    intervals = ir.speaker_intervals(np.stack(list(comps.values()), 1), data["group"], seed, DRAWS)
    return dict(**summarize(data, n), paired=dict(zip(comps, intervals, strict=True)))


def exploratory():
    """Publish the entire sharpness sweep that motivated this test on older examples."""
    old = read(previous.ROOT / "circle.npz")
    settings = (0.5, 1, 2, 4, 8, 16, 32, 64)
    by_name = {}
    for name in compass.NAMES[:3]:
        d, _ = previous.validate(name)
        b = torch.tensor(d["circle_states"], dtype=torch.float64)
        directions = torch.stack([fit.fit(name, s)(b) for s in settings], 2).numpy()
        base = previous.old.INDEX[d["ids"][:, 2]]
        ids = np.stack([base, base, d["motor_source"]], 1)
        out = []
        for j in range(3):
            z = evaluate(
                directions[:, j],
                ids[:, j],
                np.arange(len(ids)),
                d["circle_candidate"] * d["scale"],
                old["hit"],
            )
            out.append(z["score"].mean(0))
        by_name[name] = np.stack(out).tolist()
    return dict(
        sharpness=settings,
        sensors=previous.he.SENSORS,
        models=by_name,
        average=np.mean(list(by_name.values()), 0).tolist(),
    )


def run(write=False):
    spec = fit.verify()
    w = world.read()
    rows = []
    models = {name: validate(name, w, spec) for name in compass.NAMES}
    for k in ("group", "scene", "repeated", "label"):
        for d in models.values():
            np.testing.assert_array_equal(d[k], next(iter(models.values()))[k])
    result = dict(
        lock=digest(fit.LOCK),
        rules=RULES,
        draws=DRAWS,
        seed=SEED,
        exploratory=exploratory(),
        sizes={},
    )
    for j, n in enumerate(SIZES):
        individual = {k: measures(k, d, w, n) for k, d in models.items()}
        full = {name: {k: summarize(r, n) for k, r in m.items()} for name, m in individual.items()}
        stats = {
            k: average([individual[name][k] for name in compass.NAMES[:3]], n, SEED + j * 100 + l)
            for l, k in enumerate(PANELS)
        }
        result["sizes"][str(n)] = dict(models=full, average=stats)
        for k, r in stats.items():
            ref = "vs_routed" if k in SPEECH else "vs_first"
            fields = ["count", "groups", "total", "mean_global", "prefer_global"]
            row = dict(
                choices=n,
                input=k,
                **{p: r[p] for p in fields},
                **dict(zip(RULES, r["rates"], strict=True)),
                angle_mixture=r["angle"][0],
            )
            for c in ["mixture", "vs_first", "vs_routed", "vs_nearest"]:
                ci = r["paired"][c]
                row.update({c + "_low": ci["ci95"][0], c + "_high": ci["ci95"][1]})
            rows.append(row)
            print(
                n,
                k,
                *(round(100 * r[x], 2) for x in ("mean_global",)),
                np.round(100 * np.asarray(r["rates"]), 2),
                np.round(100 * np.asarray(r["paired"][ref]["ci95"]), 2),
                flush=True,
            )
    primary = result["sizes"]["16"]["average"]
    decision = {
        "improvement": primary["new"]["paired"]["vs_first"]["ci95"][0] > 0,
        "voice": primary["new"]["paired"]["vs_routed"]["ci95"][0] > -0.02,
    }
    for k in ev.SENSORS[1:5]:
        decision[k] = primary[k]["paired"]["vs_first"]["ci95"][0] > -0.02
    result["criteria"] = decision
    tables.setfile(FOLDER / "radial.csv", tables.csv_text(rows), write)
    tables.setfile(FOLDER / "radial.json", result, write)
    print(decision)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
