"""Score all continuous directions with identical observed cases and frozen forecasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import harmonics

from . import (
    compass,
    parity_eval,
    tables,
)
from . import harmonic_eval as he
from . import harmonic_fit as fit
from . import parity_report as pr
from . import transfer_world as old
from . import turn_report as tr
from .download import digest
from .harmonic_world import COUNT, ROOT
from .robot_data import ensure

RULES = ("both", "first", "physical", "lookup", "raw", "local", "known", "arc")
SCORERS = ("median", "angle", "dot", "normalized_dot")
SEED = 9182100
STEP = np.arange(16)
BETWEEN = STEP % 4 != 0
VECTORS = old.headings().astype(float)
ANGLES = torch.arange(16, dtype=torch.float64) * np.pi / 8


def validate(name):
    path = ROOT / "out" / (name + ".npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    ensure(
        meta["file"] == digest(path)
        and meta["lock"] == digest(fit.LOCK)
        and meta["model"] == digest(Path("models/multimodal") / (name + ".pt"))
        and meta["data"] == digest(he.streams.DATA / "speech" / "index.json")
        and tuple(meta["sensors"]) == he.SENSORS,
        "Wrong input",
    )
    data = pr.read(path)
    ids = data["ids"]
    ensure(
        ids.shape == (COUNT, 4) and len(np.unique(ids[:, :2], axis=0)) == COUNT,
        "Repeated recording",
    )
    for j, part in enumerate(he.PARTS):
        y = ids[ids[:, 0] == j]
        np.testing.assert_array_equal(np.bincount(y[:, 2]), he.EXPECTED[j])
        ensure(np.intersect1d(y[:, 1], he.seen(part)).size == 0, "Earlier recording")
    np.testing.assert_array_equal(data["motor_source"], he.actions())
    ensure(np.all(data["motor_source"] % 2 == 1), "Motor heading appeared in calibration")
    probe = he.heading(name)
    with np.load(parity_eval.ROOT / "axes" / (name + ".npz"), allow_pickle=False) as f:
        centers = (f["centers"] - f["centers"].mean(0)) @ f["cycle"]
    for tag, reps in (("circle", 1), ("doors", 2)):
        raw = data[tag + "_states"]
        code = data[tag + "_code"]
        ensure(
            raw.shape == (COUNT * reps, 3, 192) and code.shape == (COUNT * reps, 3, 4),
            "Missing sensor",
        )
        np.testing.assert_allclose(
            probe(torch.tensor(raw).double()).numpy(), code, atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(
            data[tag + "_arc"][:, :, 0], data[tag + "_values"], atol=7e-6, rtol=1e-5
        )
        which = ids[:, 2].repeat(reps)
        np.testing.assert_allclose(
            data[tag + "_source_code"][:, 1],
            data[tag + "_words"][np.arange(len(raw)), which],
            atol=1e-5,
        )
    return data, centers


def directions(data, centers, tag):
    """Return native-frame intent for each rotation. Only the 'known' control needs source IDs."""
    z = data[tag + "_source_code"].astype(float)
    anchors = data[tag + "_words"].astype(float)
    physical = data[tag + "_values"] * data["scale"]
    arc = data[tag + "_arc"] * data["scale"]
    nearest = pr.norm(z[:, :, None] - centers).argmin(-1)

    # Affine decoder with four explicitly named anchors per scene.
    def affine(x):
        return np.concatenate([x, np.ones((*x.shape[:-1], 1))], axis=-1)

    basis = np.linalg.inv(affine(anchors)) @ VECTORS[old.INDEX]
    local = affine(z) @ basis
    source = old.INDEX[data["ids"][:, 2]]
    ids = np.stack((source, source, data["motor_source"]), 1)
    if tag == "doors":
        ids = ids.repeat(2, 0)
    p = torch.tensor(data[tag + "_code"], dtype=torch.float64)
    codes = harmonics.turn(p[:, :, None], ANGLES)
    first = harmonics.read(codes, axis=False).numpy()
    both = harmonics.read(codes).numpy()
    mats = np.stack((VECTORS, np.column_stack((-VECTORS[:, 1], VECTORS[:, 0]))), 1)
    base = np.stack((physical, VECTORS[old.INDEX[nearest]], z[..., :2], local, VECTORS[ids]), 2)
    rotated = np.einsum("bsmi,tij->bstmj", base, mats)
    out = np.concatenate(
        (both[:, :, :, None], first[:, :, :, None], rotated, arc[:, :, :, None]), 3
    )
    targets = (ids[:, :, None] + STEP) % 16
    np.testing.assert_allclose(out[:, :, :, RULES.index("known")], VECTORS[targets], atol=1e-6)
    return out, codes.numpy(), targets


def select(values, candidates, scale):
    """Each physical score uses identical candidates. The true state is deliberately absent."""
    n = len(values)
    v = values.reshape(n, -1, 2)
    c = candidates.astype(float) * scale
    radius = np.median(pr.norm(c), axis=1)
    score = pr.unit(v) @ c.transpose(0, 2, 1)
    result = dict(
        median=2 * radius[:, None, None] * score - (c * c).sum(-1)[:, None],
        angle=pr.unit(v) @ pr.unit(c).transpose(0, 2, 1),
        dot=score,
        normalized_dot=(v / scale) @ candidates.astype(float).transpose(0, 2, 1),
    )
    return {key: s.argmax(-1).reshape(values.shape[:-1]) for key, s in result.items()}


def circle_hit(world, targets, pick):
    goal = world["hit"][np.arange(len(targets))[:, None, None], targets]
    return np.take_along_axis(goal, pick, axis=-1)


def door_hit(world, targets, pick):
    """After selection take the two rotations that point along the wall normal."""
    source = targets[:, :2, 0]
    requested = world["label"].repeat(2, 0)
    shifts = (old.INDEX[requested][:, None] - source[:, :, None]) % 16
    ensure((shifts % 4 == 0).all(), "Expected integer quarter turns")
    chosen = np.take_along_axis(pick[:, :2], shifts[..., None], axis=2)
    success = np.take_along_axis(world["hit"].reshape(-1, 1, 2, 8), chosen, axis=-1)
    return (
        success.reshape(len(world["state"]), 2, 2, 2, -1)
        .transpose(0, 2, 1, 3, 4)
        .reshape(len(world["state"]), 2, 4, -1)
    )


def latent_choices(codes, candidates):
    """No position head. Compare the same probe on rotated source and candidate actions."""

    def choose(a, b):
        return (pr.unit(a) @ pr.unit(b).transpose(0, 2, 1)[:, None]).argmax(-1)

    return np.stack(
        [
            choose(codes, candidates),
            choose(codes[..., :2], candidates[..., :2]),
            choose(
                harmonics.read(torch.from_numpy(codes)).numpy(),
                harmonics.read(torch.from_numpy(candidates)).numpy(),
            ),
        ],
        -1,
    )


def field_quality(data, targets):
    code = data["circle_code"].astype(float)
    truth = harmonics.lift(torch.tensor(VECTORS[targets[:, :, 0]])).numpy()
    out = {}
    for j, k in enumerate(he.SENSORS):
        out[k] = {}
        for m, sl in (("first", slice(2)), ("double", slice(2, 4))):
            x = code[:, j, sl]
            u = truth[:, j, sl]
            out[k][m] = dict(
                cosine=float((pr.unit(x) * u).sum(-1).mean()),
                rms_error=float(np.sqrt(np.square(x - u).sum(-1).mean())),
                mean_norm=float(pr.norm(x).mean()),
            )
    return out


def measure(data, centers, circle, door):
    v, code, targets = directions(data, centers, "circle")
    correct = pr.unit(VECTORS[targets])
    angles = np.rad2deg(np.arccos((pr.unit(v) * correct[:, :, :, None]).sum(-1).clip(-1, 1)))
    picks = select(v, data["circle_candidate"], data["scale"])
    trials = {k: circle_hit(circle, targets, p) for k, p in picks.items()}
    latent = latent_choices(code, data["circle_candidate_code"].astype(float))
    lat = circle_hit(circle, targets, latent)
    u, _, goal = directions(data, centers, "doors")
    doors = {
        k: door_hit(door, goal, x)
        for k, x in select(u, data["doors_candidate"], data["scale"]).items()
    }
    detail = {}
    for j, sensor in enumerate(he.SENSORS):
        m = trials["median"][:, j]
        detail[sensor] = dict(
            counts={k: t[:, j, BETWEEN].sum((0, 1)).tolist() for k, t in trials.items()},
            mean_angle=angles[:, j, BETWEEN].mean((0, 1)).tolist(),
            by_step=m.sum(0).tolist(),
            latent=lat[:, j, BETWEEN].sum((0, 1)).tolist(),
        )
        if j < 2:
            detail[sensor].update(
                doors={k: t[:, j].sum((0, 1)).tolist() for k, t in doors.items()},
                by_word=[
                    m[data["ids"][:, 2] == i][:, BETWEEN].sum((0, 1)).tolist() for i in range(4)
                ],
            )
    values = {"circle_" + k: y[:, :, BETWEEN].mean(2) for k, y in trials.items()}
    values.update({"doors_" + k: y.mean(2) for k, y in doors.items()})
    values.update(
        circle_all=trials["median"].mean(2),
        angle_error=angles[:, :, BETWEEN].mean(2),
        latent=lat[:, :, BETWEEN].mean(2),
    )
    return detail, values, field_quality(data, targets)


def contrast(x, bs):
    idx = RULES.index
    return {
        a + "_vs_" + b: tr.interval(x[:, idx(a)] - x[:, idx(b)], bs)
        for a, b in [
            ("both", "first"),
            ("both", "physical"),
            ("first", "physical"),
            ("first", "lookup"),
            ("first", "local"),
            ("first", "arc"),
        ]
    }


def run(write=False):
    fit.verify()
    circle = pr.read(ROOT / "circle.npz")
    doors = pr.read(ROOT / "doors.npz")
    bs = tr.bootstrap(COUNT, SEED)
    scores = {}
    collection = []
    ref = None
    for name in compass.NAMES:
        data, centers = validate(name)
        if ref is None:
            ref = data["ids"]
        np.testing.assert_array_equal(data["ids"], ref)
        r, v, quality = measure(data, centers, circle, doors)
        scores[name] = dict(
            counts=r, sensor_geometry=quality, primary=contrast(v["circle_median"][:, 0], bs)
        )
        collection.append(v)
    average = {k: np.mean([v[k] for v in collection[:3]], axis=0) for k in collection[0]}
    primary = average["circle_median"]
    comparisons = {k: contrast(primary[:, j], bs) for j, k in enumerate(he.SENSORS)}
    macro = np.stack([primary[ref[:, 2] == i, :2].mean(0) for i in range(4)]).mean(0)
    out = dict(
        lock=digest(fit.LOCK),
        seed=SEED,
        methods=RULES,
        latent_methods=["four", "first", "reflected"],
        sensors=he.SENSORS,
        word_order=compass.WORDS,
        per_word=np.bincount(ref[:, 2]).tolist(),
        speakers=int(len(np.unique(ref[:, 3]))),
        recordings=COUNT,
        between=COUNT * 12,
        door=COUNT * 4,
        models=scores,
        mean_over_seeds={k: v.mean(0).tolist() for k, v in average.items()},
        mean_over_words=macro.tolist(),
        paired=comparisons,
    )
    tables.setfile(tr.FOLDER / "harmonic.json", out, write)
    print(out["speakers"], RULES)
    for k in ("circle_median", "angle_error", "doors_median", "latent"):
        print(k, np.mean(average[k], axis=0).round(4).tolist())
    print(comparisons["speech"])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
