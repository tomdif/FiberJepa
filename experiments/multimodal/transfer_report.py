"""Transfer audit. Re-choose the path from logged intents and forecasts without a simulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import (
    compass,
    tables,
)
from . import parity_report as pr
from . import transfer_eval as te
from . import transfer_world as w
from . import turn_report as tr
from .download import digest
from .robot_data import ensure

SEED = 7692711
BETWEEN = np.arange(w.DIRECTIONS) % 4 != 0


def target():
    return (w.INDEX[:, None] + np.arange(w.DIRECTIONS)) % w.DIRECTIONS


def choices(world, values, candidates):
    """Intent × predicted displacement. Accept exactly one goal per open-space program."""
    goal = target()
    ensure(
        values.ndim == 6
        and values.shape[1] == 4
        and values.shape[3] == 16
        and values.shape[-1] == 2
        and candidates.shape == (len(values), 16, 2),
        "Unexpected angle index",
    )
    scores = np.einsum("bsktmd,bjd->bsktmj", values.astype(float), candidates.astype(float))
    selected = scores.argmax(-1)
    hit = np.take_along_axis(
        world["hit"][:, goal][:, :, None, :, None, :], selected[..., None], axis=-1
    )[..., 0]
    return selected, hit


def angular_error(values, scale):
    """Absolute error in the original pixel frame. By convention zero movement is 90°."""
    directions = w.headings()[target()].astype(float)
    dot = (
        pr.unit(values.astype(float) * scale) * pr.unit(directions)[None, :, None, :, None, :]
    ).sum(-1)
    return np.rad2deg(np.arccos(dot.clip(-1, 1)))


def ring_scores(world, d):
    v = d["ring"]
    scale = d["scale"][:2]
    ensure(
        v.shape == (w.COUNT, 4, len(te.KINDS), 16, len(te.RULES), 2) and np.all(scale > 0),
        "Missing ring",
    )
    for k in ("fixed", "rounded", "none", "physical"):
        np.testing.assert_allclose(
            v[:, :, :, 0, te.RULES.index(k)], v[:, :, :, 0, 0], atol=7e-6, rtol=1e-5
        )
    for k in ("arc", "fixed", "rounded"):
        np.testing.assert_allclose(
            v[:, :, :, 8, te.RULES.index(k)], v[:, :, :, 8, 0], atol=7e-6, rtol=1e-5
        )
    truth = (world["trajectory"][:, :, -1].astype(float) - world["state"][:, None]) / scale
    _, hit = choices(world, v, d["candidates"])
    _, ideal = choices(world, v, truth)
    angle = angular_error(v, scale)
    detail = {}
    for i, k in enumerate(te.KINDS):
        detail[k] = {}
        for j, m in enumerate(te.RULES):
            p = hit[:, :, i, :, j]
            a = angle[:, :, i, :, j]
            y = ideal[:, :, i, :, j]
            detail[k][m] = dict(
                correct=int(p[:, :, BETWEEN].sum()),
                by_step=p.sum((0, 1)).tolist(),
                ideal_by_step=y.sum((0, 1)).tolist(),
                angle_by_step=a.mean((0, 1)).tolist(),
                ideal_correct=int(y[:, :, BETWEEN].sum()),
                mean_angle=float(a[:, :, BETWEEN].mean()),
                zero_motion=int((pr.norm(v[:, :, i, :, j]) < 1e-14).sum()),
            )

    def per(x, pick):
        return x[:, :, :, pick, :].mean((1, 3))

    return detail, dict(
        hit=per(hit, BETWEEN),
        angle=per(angle, BETWEEN),
        ideal=per(ideal, BETWEEN),
        cardinal=per(hit, ~BETWEEN),
        all_steps=hit.mean((1, 3)),
    )


def validate(name):
    file = te.ROOT / "out" / (name + ".npz")
    meta = json.loads(file.with_suffix(".json").read_text())
    ensure(
        meta["model"] == digest(Path("models/multimodal") / (name + ".pt"))
        and meta["file"] == digest(file)
        and meta["lock"] == digest(te.LOCK)
        and tuple(meta["doors"]) == te.DOOR
        and tuple(meta["kinds"]) == te.KINDS
        and tuple(meta["conditions"]) == te.RULES
        and meta["data"]
        == json.loads((te.turn_eval.streams.DATA / "speech" / "index.json").read_text())["dev"][
            "sha256"
        ],
        "Wrong model, source or test",
    )
    data = pr.read(file)
    oldpath = te.turn_eval.ROOT / "out" / (name + ".npz")
    ensure(
        digest(oldpath) == json.loads(oldpath.with_suffix(".json").read_text())["file"],
        "Changed old rows",
    )
    with np.load(oldpath, allow_pickle=False) as f:
        old = f["rows"]
    ensure(
        data["rows"].shape == data["speaker"].shape == (w.COUNT, 4)
        and np.unique(data["rows"]).size == data["rows"].size
        and np.intersect1d(old, data["rows"]).size == 0
        and data["door_code"].shape == (2 * w.COUNT, 4, 2, 3)
        and data["ring_code"].shape == (w.COUNT, 4, 3, 3),
        "Missing or reused examples",
    )
    return data


def contrasts(metrics, bs):
    result = {}
    for key, x in metrics.items():
        result[key] = {}
        for i, k in enumerate(te.KINDS):
            per = x[:, i]
            r = {m: tr.interval(y, bs) for m, y in zip(te.RULES, per.T, strict=True)}
            for j, m in enumerate(te.RULES[1:], 1):
                r["arc_vs_" + m] = tr.interval(per[:, 0] - per[:, j], bs)
            result[key][k] = r
    return result


def run(write=False):
    te.verify()
    door = pr.read(w.ROOT / "doors.npz")
    world = pr.read(w.ROOT / "circle.npz")
    bs = tr.bootstrap(w.COUNT, SEED)
    reference = None
    obs = {}
    groups = []
    ring = []
    for name in compass.NAMES:
        data = validate(name)
        keys = ("rows", "speaker", "scale")
        if reference is None:
            reference = {k: data[k] for k in keys}
        for k in keys:
            np.testing.assert_array_equal(reference[k], data[k])
        r, per = pr.report_doors(door, data["door"], data["paths"], te.DOOR, bs)
        q, measure = ring_scores(world, data)
        obs[name] = dict(door=r, ring=q)
        groups.append(per)
        ring.append(measure)
    doors = pr.contrasts(np.mean(groups[:3], axis=0), te.DOOR, bs)
    circle = contrasts({k: np.mean([v[k] for v in ring[:3]], axis=0) for k in ring[0]}, bs)
    out = dict(
        n_starts=w.COUNT,
        n_clips=reference["rows"].size,
        n_speakers=int(np.unique(reference["speaker"]).size),
        n_quarter=8 * w.COUNT,
        n_half=4 * w.COUNT,
        n_crossing_pairs=2 * w.COUNT,
        n_between=48 * w.COUNT,
        n_all=64 * w.COUNT,
        seed=SEED,
        seal=digest(te.LOCK),
        scores=obs,
        mean_over_seeds=dict(door=doors, ring=circle),
    )
    tables.setfile(tr.FOLDER / "compass_transfer.json", out, write)
    print(
        out["n_speakers"],
        {
            k: doors[k]
            for k in ("cycle_flip_vs_cycle", "cycle_flip_vs_snap", "cycle_flip_vs_physical")
        },
    )
    print("oblique", circle["hit"]["speech"])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
