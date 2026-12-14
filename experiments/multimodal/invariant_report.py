"""Test the registered paired voice penalty under a change of speech corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import compass, tables
from . import harmonic_report as hr
from . import invariant_eval as ev
from . import invariant_fit as fit
from . import parity_report as pr
from . import turn_report as tr
from .download import digest
from .robot_data import ensure

RULES = (*ev.RULES, "known")
SEED = 801867
DRAWS = 20000
MATRIX = np.stack((hr.VECTORS, np.column_stack((-hr.VECTORS[:, 1], hr.VECTORS[:, 0]))), 1)


def validate(name):
    path = ev.ROOT / "out" / (name + ".npz")
    record = json.loads(path.with_suffix(".json").read_text())
    spec = json.loads(ev.source.INDEX.read_text())
    ensure(
        record["file"] == digest(path)
        and record["lock"] == digest(fit.LOCK)
        and record["source"] == spec["pack"]
        and tuple(record["methods"]) == ev.RULES
        and record["model"] == digest(Path("models/multimodal") / (name + ".pt")),
        "Modified evaluation",
    )
    data = pr.read(path)
    np.testing.assert_array_equal(ev.assign(len(data["label"])), data["scene"])
    np.testing.assert_array_equal(np.bincount(data["label"]), spec["counts"])
    group = data["group"]
    ensure(
        len(np.unique(group)) == spec["groups"]
        and len(np.unique(group[data["label"] < 4])) == spec["groups_direction"]
        and len(np.unique(group[data["label"] >= 4])) == spec["groups_compass"]
        and data["direction"].shape == (len(group), len(ev.RULES), 2),
        "Missing decisions",
    )
    return data


def evaluate(direction, original, scene, circle, prev):
    v = hr.VECTORS[original]
    angle = np.rad2deg(np.arccos((pr.unit(v)[:, None] * pr.unit(direction)).sum(-1).clip(-1, 1)))
    classes = (pr.unit(direction) @ hr.old.room.AXES.T).argmax(-1)
    identified = hr.old.INDEX[classes] == original[:, None]
    results = []
    for i in range(0, len(scene), 128):
        sl = slice(i, i + 128)
        ix = scene[sl]
        goals = (original[sl, None] + hr.STEP) % 16
        requests = np.einsum("bmi,tij->btmj", direction[sl], MATRIX)
        selected = hr.select(requests, prev["circle_candidate"][ix], prev["scale"])["median"]
        hit = np.take_along_axis(circle["hit"][ix[:, None], goals], selected, -1)
        results.append(hit)
    return dict(angle=angle, recognized=identified, hit=np.concatenate(results), classes=classes)


def metrics(d, idx):
    hits = d["hit"][idx]
    successes = hits[:, hr.BETWEEN].sum((0, 1))
    return dict(
        n=int(idx.sum()),
        correct=successes.tolist(),
        total=int(idx.sum() * 12),
        all_by_angle=hits.sum(0).tolist(),
        mean_angle=d["angle"][idx].mean(0).tolist(),
        identified=d["recognized"][idx].sum(0).tolist(),
        classified=[np.bincount(y, minlength=4).tolist() for y in d["classes"][idx].T],
    )


def retention(prev, circle, name):
    n = hr.COUNT
    tested = prev["circle_states"]
    with np.load(fit.ROOT / "fit" / (name + ".npz"), allow_pickle=False) as f:
        adjusted = ev.calibrate(tested, f)
    np.testing.assert_allclose(adjusted[..., 0, :], prev["circle_code"][..., :2], atol=1e-5)
    original = hr.old.INDEX[prev["ids"][:, 2]]
    scores = {}
    for j, k in enumerate(hr.he.SENSORS):
        d = evaluate(
            adjusted[:, j], prev["motor_source"] if j == 2 else original, np.arange(n), circle, prev
        )
        scores[k] = dict(
            rates=d["hit"][:, hr.BETWEEN].mean((0, 1)).tolist(), angle=d["angle"].mean(0).tolist()
        )
    return scores


def speaker_intervals(score, groups, seed=SEED, draws=DRAWS):
    """Ratio bootstrap for a mean over recordings with speaker as sampling unit."""
    ensure(score.ndim == 2 and len(score) == len(groups) and len(score) > 0, "Speaker groups")
    keys, ids = np.unique(groups, return_inverse=True)
    buckets = np.zeros((len(keys), score.shape[1] + 1))
    np.add.at(buckets, ids, np.column_stack((score, np.ones(len(score)))))
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(0, draws, 256):
        idx = rng.integers(len(keys), size=(min(256, draws - i), len(keys)))
        values = buckets[idx].sum(1)
        samples.append(values[:, :-1] / values[:, [-1]])
    ci = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    return [
        dict(mean=float(y), ci95=interval.tolist())
        for y, interval in zip(score.mean(0), ci.T, strict=True)
    ]


def panel(values, mask, labels, group, seed):
    hit = values["hit"][mask][:, hr.BETWEEN].mean(1)
    a = RULES.index
    rows = {k: v for k, v in zip(RULES, hit.T, strict=True)}
    for k, b in [
        ("paired", "base"),
        ("direct", "base"),
        ("paired", "direct"),
        ("paired", "other"),
        ("paired", "shift"),
        ("other", "base"),
        ("paired", "key"),
        ("paired", "lookup"),
    ]:
        rows[k + "_vs_" + b] = hit[:, a(k)] - hit[:, a(b)]
    intervals = speaker_intervals(np.stack(list(rows.values()), axis=1), group[mask], seed)
    out = dict(zip(rows, intervals, strict=True))
    equal = np.stack([hit[labels[mask] == j].mean(0) for j in np.unique(labels[mask])]).mean(0)
    return dict(
        n=int(mask.sum()),
        groups=len(np.unique(group[mask])),
        equal_words=equal.tolist(),
        mean_angle=values["angle"][mask].mean(0).tolist(),
        identified=values["recognized"][mask].mean(0).tolist(),
        results=out,
    )


def run(write=False):
    fit.verify()
    circle = pr.read(hr.ROOT / "circle.npz")
    models = {}
    full = []
    ref = None
    for name in compass.NAMES:
        d = validate(name)
        if ref is None:
            ref = {k: d[k] for k in ("scene", "label", "group")}
        for k, x in ref.items():
            np.testing.assert_array_equal(d[k], x)
        labels = d["label"]
        prev, _ = hr.validate(name)
        original = hr.old.INDEX[labels % 4]
        direction = np.concatenate((d["direction"], hr.VECTORS[original][:, None]), 1)
        score = evaluate(direction, original, d["scene"], circle, prev)
        by_word = {
            word: metrics(score, labels == j)
            for j, word in enumerate(ev.source.WORDS)
            if (labels == j).any()
        }
        models[name] = dict(
            earlier=retention(prev, circle, name),
            direction=metrics(score, labels < 4),
            compass=metrics(score, labels >= 4),
            by_word=by_word,
        )
        full.append(score)
    avg = {k: np.mean([d[k] for d in full[:3]], axis=0) for k in ("hit", "angle", "recognized")}
    panels = {}
    for j, (name, subset) in enumerate((("direction", labels < 4), ("compass", labels >= 4))):
        p = panel(avg, subset, labels, ref["group"], SEED + j)
        panels[name] = p
        print(
            name,
            p["n"],
            p["groups"],
            {k: round(100 * v["mean"], 2) for k, v in p["results"].items() if k in RULES},
            p["results"]["paired_vs_base"],
            flush=True,
        )
    keep = {
        k: {
            t: np.mean([m["earlier"][k][t] for m in list(models.values())[:3]], 0).tolist()
            for t in ("rates", "angle")
        }
        for k in hr.he.SENSORS
    }
    out = dict(
        lock=digest(fit.LOCK),
        rules=RULES,
        retention_rules=fit.MODES,
        seed=SEED,
        draws=DRAWS,
        models=models,
        mean_over_seeds=panels,
        earlier=keep,
    )
    tables.setfile(tr.FOLDER / "invariant.json", out, write)
    print("Retention", keep)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
