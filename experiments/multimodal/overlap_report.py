"""Re-score opposite-goal interchange and all controls inside the written span."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import command_overlap as co
from . import compass, tables
from . import compass_metrics as cm
from . import compass_report as cr
from . import interchange as ic
from . import parity_report as pr
from . import turn_report as tr
from .download import digest
from .robot_data import ensure

SEED = 3143201
ALL = (*ic.NAMES, *(p + k for k in co.OPTIONS for p in ("in_", "out_")))


def inputs(domain, name):
    data = ic.ROOT / domain / (name + ".npz")
    updated = co.ROOT / domain / (name + ".npz")
    meta = json.loads(data.with_suffix(".json").read_text())
    info = json.loads(updated.with_suffix(".json").read_text())
    model = digest(Path("models/multimodal") / (name + ".pt"))
    plane = ic.ORIGIN / "out" / (name + ".npz")
    ensure(
        meta["model"] == info["model"] == model
        and info["reference"] == meta["file"] == digest(data)
        and info["file"] == digest(updated)
        and meta["seal"] == digest(ic.plane_eval.LOCK)
        and meta["code"] == digest(ic.__file__)
        and info["seal"] == digest(co.LOCK)
        and tuple(meta["conditions"]) == ic.NAMES
        and tuple(info["conditions"]) == co.OPTIONS
        and meta["plane"] == digest(plane),
        "Modified interventions",
    )
    base = pr.read(data)
    ext = pr.read(updated)
    p = cr.load(name, True)
    s = json.loads((ic.streams.DATA / "speech" / "index.json").read_text())["test"]["sha256"]
    if domain == "tworoom":
        expected = digest(cr.SECOND)
        ids = p["rows"].repeat(2, 0)
        scenes = np.arange(len(ids) // 2)
    else:
        ref = json.loads((ic.streams.DATA / "pusht" / "index.json").read_text())["test"]
        expected = ref["sha256"]
        ids = p["rows"]
        scenes = np.sort(ref["episodes"])
    np.testing.assert_array_equal(base["ids"], ids)
    np.testing.assert_array_equal(base["unit"], scenes.repeat(2))
    ensure(
        meta["source"] == expected
        and meta["speech"] == s
        and ext["coordinates"].shape == (len(ids), len(co.OPTIONS), 8, 3),
        "Invalid source",
    )
    v = np.concatenate([base["offset"], ext["offset"].reshape(len(ids), 4, -1, 2)], axis=2)
    ensure(v.shape == (len(ids), 4, len(ALL), 2), "Incomplete outputs")
    for a, b in (("motor_only", "derivative"), ("random_only", "random")):
        for k, label in (("in_", b), ("out_", "rest_" + b)):
            np.testing.assert_allclose(
                v[:, :, ALL.index(k + a)], v[:, :, ALL.index(label)], atol=5e-6, rtol=1e-5
            )
    np.testing.assert_array_equal(v[:, ic.REVERSE, 0], v[:, :, 3])
    np.testing.assert_array_equal(v[:, ic.REVERSE, 1], v[:, :, 2])
    return v, base, ext["coordinates"]


def completions(coords):
    voice, text = coords[:, :, :4].astype(float), coords[:, :, 4:].astype(float)
    out = {}
    for k, op in zip(
        ("direct", "completion", "wrong1", "wrong2"), [np.eye(4), *cm.COMPLETE], strict=True
    ):
        distance = pr.norm((op @ voice)[:, :, :, None] - text[:, :, None])
        match = distance.argmin(-1) == np.arange(4)
        out[k] = match.sum((0, 2)).tolist()
    return out


def measure(v, base, w):
    disp = v * base["scale"]
    movement = disp - disp[:, :, :1]
    full = movement[:, :, 2:3]
    align = (movement * full).sum((0, 1, 3)) / (full * full).sum()
    sq = np.sqrt(np.square(movement).sum(-1).mean((0, 1)))
    if w is None:
        k = np.abs(disp).argmax(-1)
        classes = k * 2 + (np.take_along_axis(disp, k[..., None], -1)[..., 0] < 0)
        donor = classes == np.asarray(ic.REVERSE)[None, :, None]
        original = classes == np.arange(4)[None, :, None]
        opposite = donor.reshape(-1, 2, 4, len(ALL))
        own = original.reshape(opposite.shape)
        by_door = {}
    else:
        ids = w["label"].repeat(2, 0)
        chosen = np.einsum("ncmd,nkd->ncmk", v.astype(float), base["motor"].astype(float)).argmax(
            -1
        )
        chosen = chosen[np.arange(len(ids))[:, None], ids].reshape(-1, 2, 2, len(ALL))
        opposite = np.take_along_axis(w["hit"][:, :, ::-1], chosen, -1)
        own = np.take_along_axis(w["hit"], chosen, -1)
        crossing = w["cross"][:, ::-1, None]
        changed = chosen[:, 0] != chosen[:, 1]
        by_door = dict(
            change_crossing=(changed & crossing).sum((0, 1)).tolist(),
            both_crossing=(opposite.all(1) & crossing).sum((0, 1)).tolist(),
            change_open=(changed & ~crossing).sum((0, 1)).tolist(),
        )
    original_ok = own[..., 0, None]
    ensure(not np.any(own & opposite), "One path cannot reach both endpoints")
    output = dict(
        opposite=opposite.sum((0, 1, 2)).tolist(),
        original=own.sum((0, 1, 2)).tolist(),
        flipped_from_success=(opposite & original_ok).sum((0, 1, 2)).tolist(),
        donor_fraction=align.tolist(),
        rms_shift=sq.tolist(),
        mean_edit_norm=base["edit_norm"].mean((0, 1)).tolist(),
        **by_door,
    )
    return output, opposite.mean((1, 2))


def contrasts(per, bs):
    x = {k: v for k, v in zip(ALL, per.T, strict=True)}
    null = np.stack([x["in_null" + str(i)] for i in range(co.RANDOM)])
    x["null_average"] = null.mean(0)
    out = {k: tr.interval(v, bs) for k, v in x.items() if "_null" not in k}
    for a, b in (
        ("derivative", "pca"),
        ("derivative", "rest_derivative"),
        ("in_motor", "derivative"),
        ("in_motor", "out_motor"),
        ("in_motor", "null_average"),
        ("in_motor", "in_whole"),
    ):
        out[a + "_vs_" + b] = tr.interval(x[a] - x[b], bs)
    out["null_quantiles"] = np.quantile(null.mean(1), [0, 0.5, 0.95, 1]).tolist()
    return out


def run(write=False):
    co.seal()
    for domain in ic.DOMAINS:
        w = pr.read(cr.SECOND) if domain == "tworoom" else None
        n = 128 if w is not None else 64
        bs = tr.bootstrap(n, SEED)
        per = []
        models = {}
        for name in compass.NAMES:
            v, base, c = inputs(domain, name)
            row, rate = measure(v, base, w)
            per.append(rate)
            row.update(contrasts=contrasts(rate, bs), retrieval=completions(c))
            models[name] = row
        avg = contrasts(np.mean(per[:3], axis=0), bs)
        out = dict(
            seal=digest(co.LOCK),
            seed=SEED,
            units=n,
            decisions=512,
            queries=8 * n,
            edits=ALL,
            initial=ic.NAMES,
            projections=co.OPTIONS,
            scores=models,
            mean_over_seeds=avg,
        )
        tables.setfile(tr.FOLDER / ("overlap_" + domain + ".json"), out, write)
        print(
            domain,
            {
                k: avg[k]
                for k in (
                    "derivative_vs_pca",
                    "in_motor",
                    "out_motor",
                    "in_motor_vs_null_average",
                    "null_quantiles",
                )
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
