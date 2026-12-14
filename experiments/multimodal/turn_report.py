"""Reconstruct every rotated decision, aggregated by complete room starts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import compass, speech_world, tables, turn_fit
from . import turn_eval as ev
from .download import digest
from .robot_data import ensure
from .turn_world import COUNT, ROOT

FOLDER = tables.FOLDER / "geometry"
AT = ev.METHODS.index
NULL = np.arange(AT("null0"), AT("null63") + 1)
SEED = 461891


def bootstrap(n, seed=SEED):
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=20_000) / n


def interval(x, w):
    y = np.asarray(x, np.float64)
    ensure(y.shape == (w.shape[1],) and np.isfinite(y).all(), "Expected one measurement per group")
    return dict(mean=float(y.mean()), ci95=np.quantile(w @ y, [0.025, 0.975]).tolist())


def choices(w, values, motor):
    """Select only with numerical intents and predicted outcomes, then check ground truth."""
    b = len(w["label"])
    ensure(
        values.shape == (2 * b, 3, 4, len(ev.METHODS), 2) and motor.shape == (2 * b, 8, 2),
        "Missing candidates",
    )
    for perm, step in zip(ev.ORDER, ev.STEPS, strict=True):
        expected = speech_world.AXES.copy()
        for _ in range(step % 4):
            expected = np.column_stack((-expected[:, 1], expected[:, 0]))
        np.testing.assert_array_equal(speech_world.AXES[list(perm)], expected)
    # Rotation maps SOURCE -> TARGET. Both eligible target directions are in w['label'].
    query = np.argsort(np.asarray(ev.ORDER), axis=1)[:, w["label"]].transpose(1, 0, 2)
    score = np.einsum("ntqmd,nkd->ntqmk", values.astype(float), motor.astype(float))
    selected = score.argmax(-1).reshape(b, 2, 3, 4, len(ev.METHODS))
    chosen = np.take_along_axis(selected, query[:, None, :, :, None], axis=3)
    hit = np.take_along_axis(w["hit"][:, :, None, :, :], chosen, axis=-1)
    return chosen, hit, query


def validate(name, w):
    file = ROOT / "out" / (name + ".npz")
    info = json.loads(file.with_suffix(".json").read_text())
    ensure(
        info["file"] == digest(file)
        and info["lock"] == digest(turn_fit.LOCK)
        and tuple(info["methods"]) == ev.METHODS
        and info["model"] == digest(Path("models/multimodal") / (name + ".pt"))
        and info["data"]
        == json.loads((ev.streams.DATA / "speech" / "index.json").read_text())["dev"]["sha256"],
        "Altered model, evaluation or speech pack",
    )
    with np.load(file, allow_pickle=False) as f:
        d = dict(f)
    ensure(
        d["coords"].shape == (2 * COUNT, 4, 3, 2, 2)
        and d["speaker"].shape == d["rows"].shape == (COUNT, 4)
        and np.unique(d["rows"]).size == 4 * COUNT
        and all(np.isfinite(z).all() for z in d.values()),
        "Invalid query set",
    )
    v = d["values"]
    reference = v[:, 0, :, AT("none")]
    for i, order in enumerate(ev.ORDER):
        np.testing.assert_array_equal(v[:, i, :, AT("none")], reference)
        np.testing.assert_array_equal(v[:, i, :, AT("target_audio")], reference[:, order])
        for k in turn_fit.PLANES:
            j = 1 - i if i < 2 else i
            np.testing.assert_allclose(
                v[:, i, :, AT(k + "_inverse")], v[:, j, :, AT(k)], rtol=0, atol=1.0e-5
            )
    selected, hit, source = choices(w, v, d["motor"])
    # The unedited target controls give the same policy, independent of the turn label.
    for k in ("target_audio", "target_text"):
        y = selected[..., AT(k)]
        np.testing.assert_array_equal(y, np.repeat(y[:, :, :1], 3, axis=2))
    return selected, hit, source, d["rows"], d["speaker"]


def summarize(w, selected, hit, source, bs):
    v = hit[:, :, :2]
    per = v.mean((1, 2, 3))
    changed = selected[:, 0, :2] != selected[:, 1, :2]
    cross = w["cross"]
    counts = {}
    for j, k in enumerate(ev.METHODS):
        z = hit[..., j]
        q = z[:, :, :2]
        success = q.all(axis=1)
        chosen = changed[..., j]
        stats = dict(
            quarter=int(q.sum()),
            separate=z.sum((0, 1, 3)).tolist(),
            both_doors_crossing=int((success & cross[:, None]).sum()),
            change_crossing=int((chosen & cross[:, None]).sum()),
            change_open=int((chosen & ~cross[:, None]).sum()),
            both_signs_all=int(q.all(axis=(1, 2, 3)).sum()),
            by_target=[int((q & (w["label"][:, None, None, :] == i)).sum()) for i in range(4)],
            by_input=[int((q & (source[:, None, :2] == i)).sum()) for i in range(4)],
            by_door=q.sum((0, 2, 3)).tolist(),
        )
        ensure(
            sum(stats["by_target"]) == sum(stats["by_input"]) == stats["quarter"],
            "Uncovered commands",
        )
        counts[k] = stats
    contrasts = {}
    for k in ("motor", "combined", "motor_swap", "motor_fixed_swap"):
        contrasts[k] = {}
        for alt in ("null", "physical", "target_audio", "none", "motor_only"):
            y = per[:, NULL].mean(1) if alt == "null" else per[:, AT(alt)]
            contrasts[k][alt] = interval(per[:, AT(k)] - y, bs)
    return dict(
        counts=counts,
        paired=contrasts,
        random_summary=np.quantile(per[:, NULL].mean(0), [0, 0.5, 0.95, 1]).tolist(),
    ), per


def run(write=False):
    turn_fit.verify()
    with np.load(ROOT / "rooms.npz", allow_pickle=False) as f:
        w = dict(f)
    bs = bootstrap(COUNT)
    scores = {}
    observed = []
    common = None
    for name in compass.NAMES:
        selected, hit, q, rows, people = validate(name, w)
        if common is None:
            common = (rows, people)
        else:
            np.testing.assert_array_equal(rows, common[0])
            np.testing.assert_array_equal(people, common[1])
        r, per = summarize(w, selected, hit, q, bs)
        scores[name] = r
        observed.append(per)
        print(name, {k: v["quarter"] for k, v in r["counts"].items() if not k.startswith("null")})
    mean = np.mean(observed[:3], axis=0)
    group = {k: interval(mean[:, AT(k)], bs) for k in ev.METHODS if not k.startswith("null")}
    controls = mean[:, NULL].mean(1)
    group["null_mean"] = interval(controls, bs)
    for k in ("motor", "combined"):
        group[k + "_vs_null"] = interval(mean[:, AT(k)] - controls, bs)
        for ctrl in ("physical", "target_audio", "motor_only"):
            group[k + "_vs_" + ctrl] = interval(mean[:, AT(k)] - mean[:, AT(ctrl)], bs)
    output = dict(
        n_speakers=int(np.unique(common[1]).size),
        n_clips=int(common[0].size),
        n_starts=COUNT,
        seal=digest(turn_fit.LOCK),
        scores=scores,
        mean_over_seeds=group,
    )
    tables.setfile(FOLDER / "turn.json", output, write)
    print(
        output["n_speakers"],
        {
            k: v
            for k, v in group.items()
            if k in ("null_mean", "motor", "motor_vs_null", "combined", "physical")
        },
    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
