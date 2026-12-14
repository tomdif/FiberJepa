"""Recompute all local inverse and control results from archived forecast vectors."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import consequence_probe as probe
from . import radial_report as r
from .download import digest
from .robot_data import ensure

PATH = r.FOLDER
NAMES = r.compass.NAMES
DRAWS = 20000


def observations(d, tag, n, vectors):
    """Align stored vectors with the fixed heading, permutation and recording assignment."""
    _, ids, scene, group = r.panel(d, "text" if tag == "other_text" else tag, n)
    if tag in r.SPEECH:
        mask = (d["label"] >= 4) == tag.startswith("aliases")
        if tag in ("new", "aliases_new"):
            mask &= ~d["repeated"]
        z = vectors["voice"][mask]
    elif tag in ("text", "other_text"):
        x = vectors[tag]
        z = (np.broadcast_to(x[None], (r.world.COUNT, *x.shape)) if x.ndim == 3 else x).reshape(
            len(ids), -1, 2
        )
    else:
        z = vectors[tag][scene, ids * (r.world.SIZE // n)]
    ensure(
        len(z) == len(ids) and z.ndim == 3 and z.shape[-1] == 2 and np.isfinite(z).all(),
        "Bad vectors",
    )
    return z, ids, scene, group


def measure(w, d, vectors, n, panels):
    perm, hit = r.world.trials(w, n)
    candidates = d["candidate"][np.arange(len(perm))[:, None], perm] * d["scale"]
    out = {}
    for tag in panels:
        z, ids, scene, group = observations(d, tag, n, vectors)
        out[tag] = dict(**r.evaluate(z, ids, scene, candidates, hit), group=group, source=ids)
    return out


def summary(row):
    return dict(
        rows=len(row["source"]),
        groups=len(np.unique(row["group"])),
        rates=row["score"].mean(0).tolist(),
        angle=row["angle"].mean(0).tolist(),
        by_turn=row["hits"].tolist(),
    )


def pooled(rows, methods, pairs, seed):
    for row in rows[1:]:
        for k in ("source", "group"):
            np.testing.assert_array_equal(row[k], rows[0][k])
    x = np.mean([v["score"] for v in rows], 0)
    values = {a + " minus " + b: x[:, methods.index(a)] - x[:, methods.index(b)] for a, b in pairs}
    ci = r.ir.speaker_intervals(np.stack(list(values.values()), 1), rows[0]["group"], seed, DRAWS)
    return dict(
        rates=x.mean(0).tolist(),
        angle=np.mean([v["angle"] for v in rows], (0, 1)).tolist(),
        intervals=dict(zip(values, ci, strict=True)),
    )


def validate(name, base, spec):
    path = probe.ROOT / "out" / (name + ".npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    ensure(
        meta["file"] == digest(path)
        and meta["dev"] == digest(probe.prev.ROOT / "out" / path.name)
        and meta["model"] == spec["parameters"][name]["checkpoint"]
        and meta["code"] == digest(probe.__file__)
        and meta["operation"] == digest(probe.op.__file__)
        and tuple(meta["methods"]) == probe.METHODS
        and tuple(meta["features"]) == probe.FEATURES,
        "Bad inverse setup",
    )
    d = r.read(path)
    expected = probe.op.ring(probe.COUNT, radius=probe.RADIUS, offset=probe.OFFSET, device="cpu")
    np.testing.assert_allclose(d["probes"], expected.numpy(), atol=1e-6)
    for k in probe.PARTS:
        dims = base[k].shape[:-1]
        ensure(
            d[k].shape == (*dims, len(probe.METHODS), 2)
            and d[k + "_residual"].shape == (*dims, len(probe.FEATURES)),
            "Missing probes",
        )
        if k in ("picture", "text", "voice"):
            np.testing.assert_allclose(d[k][..., 1, :], base[k][..., 10:12], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(
        d["picture"][..., 0, :], base["picture"][..., 12:14], atol=1e-5, rtol=1e-4
    )
    return d


def report(write=False):
    spec = r.fit.verify()
    w = r.world.read()
    base = {k: r.validate(k, w, spec) for k in NAMES}
    views = {k: validate(k, base[k], spec) for k in NAMES}
    result = dict(
        methods=probe.METHODS, models=NAMES, draws=DRAWS, sizes={}, lock=digest(r.fit.LOCK)
    )
    rows = []
    for n in r.SIZES:
        scores = {k: measure(w, base[k], views[k], n, r.PANELS) for k in NAMES}
        groups = {}
        for j, tag in enumerate(r.PANELS):
            data = [scores[k][tag] for k in NAMES[:3]]
            pairs = [("action", "inverse"), ("action", "zero_action"), ("action", "goal")]
            average = pooled(data, probe.METHODS, pairs, 548403 + n * 100 + j)
            groups[tag] = dict(average=average, models={k: summary(scores[k][tag]) for k in NAMES})
            rows.append(
                dict(
                    choices=n, input=tag, **dict(zip(probe.METHODS, average["rates"], strict=True))
                )
            )
            print(n, tag, np.round(100 * np.array(average["rates"])[[0, 4, 5, 6]], 2), flush=True)
        result["sizes"][str(n)] = groups
    r.tables.setfile(PATH / "consequences.csv", r.tables.csv_text(rows), write)
    r.tables.setfile(PATH / "consequences.json", result, write)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    report(p.parse_args().write)
