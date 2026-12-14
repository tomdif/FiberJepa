"""Evaluate the third coordinate, including all six cycles and the original controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import compass, speech_world, tables
from . import parity_eval as pe
from . import turn_eval as ev
from . import turn_report as tr
from .download import digest
from .robot_data import ensure

CONTROLS = ("none", "target_audio", "target_text", "physical", "physical_units")
RULES = (*pe.RULES, *CONTROLS)
SEED = 921462


def read(path):
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    ensure(all(np.isfinite(x).all() for x in d.values()), "Nonfinite observations")
    return d


def norm(z):
    return np.linalg.norm(z, axis=-1)


def unit(z):
    return z / np.maximum(norm(z)[..., None], 1.0e-14)


def check_code(coords, name):
    """Orient only the sign readout with the development midpoint contrast."""
    data = read(pe.ROOT / "axes" / (name + ".npz"))
    x = data["centers"].astype(float)
    x -= x.mean(0)
    midpoint = x[:2].mean(0) - x[2:].mean(0)
    labels = np.array([1, 1, -1, -1])[None, :, None]
    out = {}
    for j, k in enumerate(pe.ORIENT):
        q = data[k]
        score = (midpoint @ q[:, 2]).item()
        signed = coords[:, :, j, :, 2] * np.sign(score)
        hits = signed * labels > 0
        centers = x @ q
        out[k] = dict(
            midpoint_cosine=float(abs(score) / norm(midpoint)),
            centers=centers.tolist(),
            correct=hits.sum((0, 1)).tolist(),
            correct_by_word=hits.sum(0).tolist(),
            n=int(hits.shape[0] * 4),
            speech_text_distance=float(norm(coords[:, :, j, 0] - coords[:, :, j, 1]).mean()),
            speech_to_other_text_distance=float(
                np.mean(
                    [
                        norm(coords[:, :, j, 0] - np.roll(coords[:, :, j, 1], r, axis=1)).mean()
                        for r in range(1, 4)
                    ]
                )
            ),
        )
    return dict(axes=out, orders=data["orders"].tolist())


def doors(w, v, motor, rules):
    """Apply all rules to the same candidate list. Use the goals only to score each choice."""
    starts = len(w["label"])
    ensure(
        v.shape == (starts * 2, 3, 4, len(rules), 2) and motor.shape == (starts * 2, 8, 2),
        "Missing prediction",
    )
    queries = np.argsort(ev.ORDER, axis=1)[:, w["label"]].transpose(1, 0, 2)
    v = v.astype(float).reshape(starts, 2, 3, 4, len(rules), 2)
    source = np.take_along_axis(v, queries[:, None, :, :, None, None], axis=3)
    score = np.einsum("bdtsmi,bdki->bdtsmk", source, motor.astype(float).reshape(starts, 2, 8, 2))
    chosen = score.argmax(-1)
    hit = np.take_along_axis(w["hit"][:, :, None], chosen, axis=-1)
    cos = (unit(source) * speech_world.AXES[w["label"]][:, None, None, :, None]).sum(-1)
    for axis in pe.ORIENT:
        i, j = rules.index(axis), rules.index(axis + "_flip")
        np.testing.assert_array_equal(v[:, :, 2, :, i], v[:, :, 2, :, j])
    for ctrl in ("target_text", "target_audio"):
        idx = rules.index(ctrl)
        np.testing.assert_array_equal(chosen[..., idx], chosen[:, :, :1, :, idx].repeat(3, axis=2))
    return chosen, hit, cos


def report_doors(w, v, motor, rules, bs):
    chosen, hit, cos = doors(w, v, motor, rules)
    xt = w["cross"][:, None, :]
    per = hit[:, :, :2].mean((1, 2, 3))
    summary = {}
    for j, k in enumerate(rules):
        q = hit[:, :, :2, :, j]
        x = cos[:, :, :2, :, j]
        changed = chosen[:, 0, :2, :, j] != chosen[:, 1, :2, :, j]
        summary[k] = dict(
            quarter=int(q.sum()),
            turns=hit[..., j].sum((0, 1, 3)).tolist(),
            by_door=q.sum((0, 2, 3)).tolist(),
            by_goal=[int((q & (w["label"][:, None, None, :] == i)).sum()) for i in range(4)],
            all_eight=int(q.all((1, 2, 3)).sum()),
            changed_crossing=int((changed & xt).sum()),
            success_both_crossing=int((q.all(1) & xt).sum()),
            changed_open=int((changed & ~xt).sum()),
            positive=int((x > 0).sum()),
            mean_cosine=float(x.mean()),
        )
    out = dict(counts=summary, paired=contrasts(per, rules, bs))
    return out, per


def contrasts(per, rules, bs):
    col = {k: per[:, i] for i, k in enumerate(rules)}
    d = {k: tr.interval(x, bs) for k, x in col.items()}
    for k in pe.ORIENT:
        for ref in (k, "physical", "snap", "target_audio", "affine", "cycle_swap3"):
            method = k + "_flip"
            d[method + "_vs_" + ref] = tr.interval(col[method] - col[ref], bs)
    return d


def validate(name, w):
    ref = ev.ROOT / "out" / (name + ".npz")
    path = pe.ROOT / "out" / (name + ".npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    ensure(
        meta["ref"] == digest(ref)
        and meta["seal"] == digest(pe.LOCK)
        and meta["file"] == digest(path)
        and meta["model"] == digest(Path("models/multimodal") / (name + ".pt"))
        and tuple(meta["methods"]) == pe.RULES,
        "Changed inputs or parameters",
    )
    data = read(path)
    prev = read(ref)
    ensure(data["coords"].shape == (2 * len(w["label"]), 4, 3, 2, 3), "Malformed codes")
    for k in ("motor", "combined", "motor_swap", "combined_swap"):
        np.testing.assert_allclose(
            data["values"][..., pe.RULES.index(k), :],
            prev["values"][..., ev.METHODS.index(k), :],
            atol=7e-6,
            rtol=1e-5,
        )
    values = np.concatenate(
        (data["values"], prev["values"][..., [ev.METHODS.index(k) for k in CONTROLS], :]), axis=-2
    )
    return values, prev["motor"], check_code(data["coords"], name)


def run(write=False):
    pe.verify()
    w = read(ev.ROOT / "rooms.npz")
    n = len(w["label"])
    bs = tr.bootstrap(n, SEED)
    scores = {}
    rates = []
    for name in compass.NAMES:
        v, motor, diag = validate(name, w)
        r, per = report_doors(w, v, motor, RULES, bs)
        r["geometry"] = diag
        scores[name] = r
        rates.append(per)
    out = dict(
        n_starts=n,
        n_quarter=8 * n,
        n_half=4 * n,
        n_crossing_pairs=2 * n,
        seal=digest(pe.LOCK),
        coordinates=["speech", "text"],
        seed=SEED,
        scores=scores,
        mean_over_seeds=contrasts(np.mean(rates[:3], axis=0), RULES, bs),
    )
    tables.setfile(tr.FOLDER / "parity.json", out, write)
    print(
        {
            k: d
            for k, d in out["mean_over_seeds"].items()
            if k
            in ("motor_flip_vs_motor", "cycle_flip", "cycle_flip_vs_cycle", "cycle_flip_vs_snap")
        }
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
