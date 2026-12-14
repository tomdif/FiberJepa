"""Recompute compass geometry, paired completions and policies from recorded inner products."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import compass as cp
from . import compass_metrics as m
from . import motor_plane, speech_world, tables
from . import parity_report as pr
from . import plane_eval as pe
from . import turn_report as tr
from .download import digest
from .robot_data import ensure

FIRST = cp.ROOT.parent / "rooms" / "test.npz"
SECOND = pe.ROOT / "fresh.npz"
SEEDS = (821103, 821104)


def load(name, second):
    path = (pe.ROOT / "out" if second else cp.ROOT) / (name + ".npz")
    info = json.loads(path.with_suffix(".json").read_text())
    data = pr.read(path)
    if second:
        ensure(info["seal"] == digest(pe.LOCK), "Wrong projection")
    else:
        ensure(
            info["code"] == digest(cp.__file__)
            and info["world"] == digest(FIRST)
            and info["seed"] == cp.SEED
            and info["batch"] == cp.BATCH
            and tuple(info["words"]) == cp.WORDS,
            "Changed study",
        )
    ensure(
        info["file"] == digest(path)
        and info["model"] == digest(Path("models/multimodal") / (name + ".pt"))
        and info["data"]
        == json.loads((cp.streams.DATA / "speech" / "index.json").read_text())["test"]["sha256"],
        "Changed output, model or source",
    )
    n = pe.COUNT if second else speech_world.COUNT["test"]
    ensure(
        data["rows"].shape == data["speaker"].shape == (n, 4)
        and np.unique(data["rows"]).size == 4 * n,
        "Missing speech groups",
    )
    return data


def order(w):
    x = w["plan"].mean(-2)
    ids = np.abs(x).argmax(-1) * 2 + (x.sum(-1) < 0)
    np.testing.assert_array_equal(speech_world.AXES[ids], x)
    np.testing.assert_array_equal(np.sort(ids), np.broadcast_to(np.arange(4).repeat(2), ids.shape))
    gap = w["trajectory"][:, :, None, :, -1] - w["goal"][:, None, :, None]
    np.testing.assert_array_equal(np.linalg.norm(gap, axis=-1) < speech_world.RADIUS, w["hit"])
    return ids


def scores(w, g, z, keys=False):
    pairs = [
        ("speech", "text"),
        ("text", "speech"),
        ("speech", "motor"),
        ("motor", "speech"),
        ("text", "motor"),
    ]
    if keys:
        pairs.extend([("cue", "text"), ("text", "cue"), ("cue", "motor"), ("speech", "observed")])
    else:
        pairs.extend([("blind_speech", "blind_text"), ("synthetic", "text")])
    shapes = {}
    for k in z:
        if k.endswith("_all"):
            continue
        t = m.shape(z[k], g)
        shapes[k] = dict(
            closure=t["closure"].mean((0, 1)).tolist(),
            abs_cosine=float(np.abs(t["angle_cosine"]).mean()),
            ratio=float(t["ratio"].mean()),
            rms=float(t["rms"].mean()),
            mean_squared_distances=t["distances"].mean((0, 1)).tolist(),
        )
    totals = {}
    for a, b in pairs:
        hit = {k: guess == np.arange(4) for k, guess in m.transfer(z[a], g, z[b]).items()}
        totals[a + "_to_" + b] = {k: int(h.sum()) for k, h in hit.items()}
        if a == "speech" and b == "text":
            main = hit["completion"]
            counts = main.sum((0, 1)).tolist()
    actions = {}
    if not keys:
        for k, (c, h) in m.action(w, z, g).items():
            cross = w["cross"]
            actions[k] = dict(
                hit=int(h.sum()),
                both=int((h.all(1) & cross).sum()),
                crossing_change=int(((c[:, 0] != c[:, 1]) & cross).sum()),
            )
    return dict(shapes=shapes, hits=totals, by_query=counts, action=actions), main


def evaluate(w, d, second):
    perm = order(w)
    out = {}
    hits = {}
    for key, data in d.items():
        if key in ("speaker", "rows"):
            continue
        g = data if data.shape[-1] == 28 else data @ data.swapaxes(-1, -2)
        ensure(g.shape == (len(perm), 2, 28, 28), "Unexpected measurements")
        np.testing.assert_allclose(g, g.swapaxes(-1, -2), atol=1e-10)
        z = (
            m.weights(cp.WORDS4, cp.EXTENTS, perm)
            if key == "key"
            else m.weights(cp.BLOCKS, cp.SIZES, perm)
        )
        out[key], hits[key] = scores(w, g, z, key == "key")
        if not second and key in ("latent", "decoder"):
            for j in (0, 2):
                projected, keep = motor_plane.project(g, z["motor_all"], j)
                label = key + ("_pc12" if j == 0 else "_pc34")
                rec, hits[label] = scores(w, projected, z)
                out[label] = dict(motor_fraction=float(keep.mean()), **rec)
    return out, hits


def compare(hits, people, lhs, rhs, bs):
    delta = hits[lhs].astype(float) - hits[rhs]
    rates = delta.mean((1, 2))
    # Each completed row depends on three different clips. Omit *entire* groups touching
    # a speaker so that no remaining query uses even one of their recordings.
    leave = np.stack([rates[~(people == p).any(1)].mean() for p in np.unique(people)])
    result = dict(
        paired=tr.interval(rates, bs),
        leave_one_speaker_out_range=[float(leave.min()), float(leave.max())],
    )
    return result


def report(second, write):
    w = pr.read(SECOND if second else FIRST)
    n = len(w["state"])
    bs = tr.bootstrap(n, SEEDS[second])
    observed = []
    models = {}
    ref = None
    lhs, rhs = ("decoder_derivative", "decoder_pca") if second else ("latent", "key")
    for name in cp.NAMES:
        d = load(name, second)
        if second:
            with np.load(cp.ROOT / (name + ".npz"), allow_pickle=False) as f:
                ensure(np.intersect1d(d["rows"], f["rows"]).size == 0, "Reused recording")
        if ref is None:
            ref = d["rows"], d["speaker"]
        np.testing.assert_array_equal(ref[0], d["rows"])
        np.testing.assert_array_equal(ref[1], d["speaker"])
        row, h = evaluate(w, d, second)
        models[name] = dict(layers=row, **compare(h, ref[1], lhs, rhs, bs))
        observed.append(h)
        print(name, {k: int(y.sum()) for k, y in h.items()})
    average = {k: np.mean([v[k] for v in observed[:3]], axis=0) for k in observed[0]}
    summary = {k: tr.interval(v.mean((1, 2)), bs) for k, v in average.items()}
    out = dict(
        world=digest(SECOND if second else FIRST),
        n_starts=n,
        n_speakers=int(np.unique(ref[1]).size),
        recordings=4 * n,
        queries=8 * n,
        decisions=4 * n,
        seed=SEEDS[second],
        contrast=[lhs, rhs],
        scores=models,
        mean_over_seeds=summary,
        **compare(average, ref[1], lhs, rhs, bs),
    )
    tables.setfile(tr.FOLDER / ("plane.json" if second else "compass.json"), out, write)
    print(out["paired"], out["leave_one_speaker_out_range"])
    return out


def run(write=False):
    pe.verify()
    return [report(second, write) for second in (False, True)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    run(parser.parse_args().write)
