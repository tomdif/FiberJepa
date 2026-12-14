"""Audit the continuous composition task and the independent palette follow-up."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from . import compose_eval as ev
from . import compose_replay as motion
from . import contrast_eval as cam
from . import contrast_replay as step
from .download import digest
from .robot_data import ensure

DIR = Path("benchmarks/multimodal/scores/geometry")
DRAWS = 20000


def paired(x, groups, seed, draws=DRAWS):
    """Resample speakers at full multiplicity, keeping the original per-clip estimand."""
    ensure(
        x.ndim == 2 and groups.shape == (len(x),) and np.isfinite(x).all(), "Unpaired predictions"
    )
    _, ids = np.unique(groups, return_inverse=True)
    lengths = np.bincount(ids)
    s = len(lengths)
    cols = np.stack([np.bincount(ids, weights=y, minlength=s) for y in x.T], 1)
    rng = np.random.default_rng(seed)
    out = []
    for lo in range(0, draws, 128):
        choice = rng.integers(0, s, size=(min(128, draws - lo), s))
        # Use the same subject multiplicities in every contrast and every fit.
        bins = np.bincount(
            (choice + np.arange(len(choice))[:, None] * s).ravel(), minlength=len(choice) * s
        ).reshape(-1, s)
        out.append((bins.astype(float) @ cols) / (bins @ lengths)[:, None])
    ci = np.quantile(np.concatenate(out), [0.025, 0.975], axis=0).T
    return np.round(ci, 7)


def unit(a):
    return np.round(a, 7).tolist()


def record(a):
    hit = a < ev.world.TOLERANCE
    return dict(
        clips=a.shape[1],
        hits=hit.sum(1).tolist(),
        rate=unit(100 * hit.mean()),
        rates=unit(100 * hit.mean(1)),
        tight=unit(100 * (a < 2).mean()),
        mean=unit(a.mean()),
        median=unit(np.median(a)),
        p95=unit(np.quantile(a, 0.95)),
        maximum=unit(a.max()),
    )


def table(data):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "appearance",
            "method",
            "executed",
            "examples",
            "success_pct",
            "two_unit_pct",
            "mean_error",
            "p95_error",
            *ev.data.NAMES,
        ]
    )
    for k, t in data["results"].items():
        for m, r in t.items():
            writer.writerow(
                [
                    k,
                    m,
                    int(m in data["executed"][k]),
                    r["clips"],
                    r["rate"],
                    r["tight"],
                    r["mean"],
                    r["p95"],
                    *r["rates"],
                ]
            )
    return out.getvalue()


def save(p, content, write):
    if write:
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(content)
    ensure(p.read_text() == content, "Outdated " + str(p))


def report(contrast=False, write=False):
    spec = cam if contrast else ev
    source = spec.world
    replay = step if contrast else motion
    lock = spec.seal()
    w = source.read()
    seed = 34103615 if contrast else 4811973
    names = ev.data.NAMES
    ds = []
    info = dict(
        spec=lock,
        conditions=list(source.SHIFTS),
        models=list(names),
        steps=0,
        receipts={},
        executed={},
        results={},
        groups={},
        intervals={},
        seed=seed,
        draws=DRAWS,
    )
    for n in names:
        d = spec.load(n, w)
        tr, rec = replay.inspect(n, w, d)
        info["receipts"][n] = digest(replay.ROOT / (n + ".json"))
        info["steps"] += rec["steps"]
        if ds:
            for k in ("word", "subject"):
                np.testing.assert_array_equal(d[k], ds[0][k])
        target = motion.expected(w, d)
        for k in source.SHIFTS:
            # Only use calculated positions for additional controls in the second study.
            acts = d[k + "_actions"] if contrast else d[k]
            q = motion.ideal(w, acts)
            keys = spec.METHODS if contrast or k == ev.NORMAL else ev.MODES
            ran = list(cam.REPLAY if contrast else keys)
            ix = [keys.index(m) for m in ran]
            np.testing.assert_array_equal(tr[k], q[ix])
            q[ix] = tr[k]
            d[k + "_errors"] = np.linalg.norm(q[:, :, -1].astype(float) - target, axis=-1)
            info["executed"][k] = ran
        ds.append(d)
    info["rollouts"] = info["steps"] // ev.world.LENGTH
    data = ds[0]
    info["speakers"] = len(np.unique(data["subject"]))
    info["clips"] = len(data["word"])
    ensure(info["clips"] == ev.B and info["speakers"] == 3048, "Wrong speech panel")
    if contrast:
        info["camera_correct"] = {}
    contrasts = {}
    for k in source.SHIFTS:
        keys = spec.METHODS if contrast or k == ev.NORMAL else ev.MODES
        errors = np.stack([d[k + "_errors"] for d in ds], 1)
        by = dict(zip(keys, errors, strict=True))
        stats = info["results"][k] = {m: record(a) for m, a in by.items()}
        hits = (errors < ev.world.TOLERANCE).mean(1)
        ref = keys[0]
        controls = cam.TRIALS if contrast else (ev.PRIMARY if k == ev.NORMAL else ())
        if controls:
            contrasts[k + "/" + ref] = 100 * hits[0]
            for m in controls:
                contrasts[k + "/" + ref + "-" + m] = 100 * (hits[0] - hits[keys.index(m)])
        if contrast:
            col = k + "_camera"
            for d in ds[1:]:
                np.testing.assert_array_equal(d[col], data[col])
            correct = data[col] == (w["jitter"] if k == "camera" else 0)
            info["camera_correct"][k] = int(correct.all(1).sum())
        panels = info["groups"][k] = {}
        for j, name in enumerate(ev.corpus.WORDS):
            subset = data["word"] == j
            if subset.any():
                panels[name] = {
                    m: record(x[:, subset])
                    for m, x in by.items()
                    if m
                    in {
                        ref,
                        "nearest",
                        "continuous",
                        "known_demo",
                        "separate",
                        "given_axis",
                        "correct_word",
                    }
                }
        print(k, *(f"{m}={t['rate']:.3f}" for m, t in stats.items()), flush=True)
    ci = paired(np.column_stack(list(contrasts.values())), data["subject"], seed)
    for (key, v), bounds in zip(contrasts.items(), ci, strict=True):
        info["intervals"][key] = dict(mean=unit(v.mean()), ci95=unit(bounds))
    if contrast:

        def rate(k, m):
            return info["results"][k][m]["rate"]

        info["passed_primary"] = bool(
            info["intervals"]["rotated/mapped-unchanged"]["ci95"][0] > 0
            and rate("rotated", "mapped") > 90
            and rate("original", "mapped") >= rate("original", "unchanged") - 1
        )
        info["learned_visual_advantage"] = bool(
            info["intervals"]["rotated/mapped-separate"]["ci95"][0] > 0
        )
    else:
        info["two_cues"] = all(
            info["intervals"]["original/full-" + m]["ci95"][0] > 0
            for m in ("wrong_voice", "wrong_image")
        )
        info["sharing_gain"] = all(
            info["intervals"]["original/full-" + m]["ci95"][0] > 0
            for m in ("direct", "plain", "separate")
        )
    p = DIR / ("contrast" if contrast else "composition")
    save(p.with_suffix(".json"), json.dumps(info, allow_nan=False, indent=2) + "\n", write)
    save(p.with_suffix(".csv"), table(info), write)
    print(p, info["rollouts"], info["steps"])
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--contrast", action="store_true")
    args = p.parse_args()
    report(args.contrast, args.write)
