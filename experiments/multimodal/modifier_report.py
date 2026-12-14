"""Analyze independent language and motion factors. Never multiply the sample count."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fiberjepa.steer import apply
from fiberjepa.steering import CHECKPOINT, DURATIONS, Edit, movement, timed_commands

from . import modifier_fit as fit
from . import modifier_lock as lock
from . import modifier_room as sim
from .download import digest
from .robot_data import ensure

DRAWS = 20_000
DEST = Path("benchmarks/multimodal/scores/modifiers")
AGENTS = ("agent", "mlx")


def strata(labels, seed, draws=DRAWS):
    """Weights with exact stratum counts, independent across the two experiments."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    groups = np.unique(labels)
    w = np.zeros((draws, len(labels)), np.uint16)
    for label in groups:
        rows = np.flatnonzero(labels == label)
        w[:, rows] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=draws)
    ensure(np.all(w.sum(1) == len(labels)), "Unbalanced resamples")
    return w.astype(np.float64) / len(labels)


def interval(est, values):
    return dict(estimate=float(est), ci95=np.quantile(values, [0.025, 0.975]).tolist())


def mean(values, w):
    x = np.asarray(values)
    return interval(x.mean(), w @ x)


def measure(xy, goals, cross, w):
    """Measure velocity changes using executed positions only, excluding padding."""
    g = len(goals)
    ensure(
        xy.shape == (g, 2, 2, 2, 6, 21, 2) and goals.shape == (g, 2, 2) and cross.shape == (g, 2),
        "Invalid simulator dimensions",
    )
    ensure(np.isfinite(xy).all(), "Nonfinite simulator values")
    error = np.linalg.norm(xy[..., -1, :] - goals[:, None, None, :, None, :], axis=-1)
    success = error < 8.0
    primary = success[:, 0]
    crossed = np.broadcast_to(cross[:, None], (g, 2, 2))
    rows = []
    interventions = []
    for k in range(6):
        edit = Edit.decode(k)
        n = DURATIONS[k // 2]
        path = xy[:, 0, :, :, k]
        ensure(np.all(path[..., n:, :] == path[..., n : n + 1, :]), "Motion after stop")
        metrics = movement(path[..., : n + 1, :])
        miss = error[:, 0, :, :, k]
        right = primary[..., k]
        wrong = success[:, 1, :, :, k]
        rows.append(
            dict(
                **edit.to_dict(),
                ticks=n,
                total=int(right.size),
                hits=int(right.sum()),
                crossing_hits=int(right[crossed].sum()),
                wrong_camera=int(wrong.sum()),
                wrong_crossing=int(wrong[crossed].sum()),
                maximum_error=float(miss.max()),
                endpoint_change=float(
                    np.linalg.norm(path[..., -1, :] - xy[:, 0, :, :, 2, -1, :], axis=-1).mean()
                ),
                target_rate=mean(right.mean((1, 2)), w),
                error=mean(miss.mean((1, 2)), w),
                **{name: mean(values.mean((1, 2)), w) for name, values in metrics.items()},
            )
        )
        if k % 2 == 0:
            base = metrics["acceleration"]
        else:
            diff = metrics["acceleration"] - base
            interventions.append(
                dict(
                    ticks=n,
                    improved=int((diff < 0).sum()),
                    reduction=1 - float(metrics["acceleration"].mean() / base.mean()),
                    difference=mean(diff.mean((1, 2)), w),
                )
            )
    base = primary[..., 2]
    return primary.mean((1, 2)), dict(
        edits=rows,
        contrasts=interventions,
        groups=g,
        all_six=int(primary.all(-1).sum()),
        dropped=int((base & ~primary.all(-1)).sum()),
        all_six_rate=mean(primary.all(-1).mean((1, 2)), w),
        wrong_camera_change=mean((success[:, 1].astype(float) - primary).mean((1, 2, 3)), w),
    )


def rooms(split, w):
    file = lock.ROOT / split / "rooms.npz"
    rec = json.loads(file.with_suffix(".json").read_text())
    cases = sim.design(split)
    goals, cross = sim.targets(cases)
    ensure(
        rec["file"] == digest(file)
        and rec["model"] == CHECKPOINT
        and rec["split"] == split
        and rec["count"] == len(cases)
        and rec["seed"] == sim.SEED[split],
        "Unknown worlds",
    )
    with np.load(file, allow_pickle=False) as f:
        scores = f["scores"]
        ensure(
            scores.shape == (len(cases), 2, 2, 8) and np.isfinite(scores).all(),
            "Invalid route scores",
        )
        choices = sim.choices(cases, scores)
        ensure(
            np.array_equal(f["goals"], goals)
            and np.array_equal(f["cross"], cross)
            and np.array_equal(f["routes"], choices),
            "Different route or target",
        )
        xy = f["xy"]
        initial = np.stack([x[2] for x in cases])
        ensure(np.all(xy[..., 0, :] == initial[:, None, None, None, None, :]), "Origin mismatch")
        ensure(
            f["images"].dtype == np.uint8 and f["images"].shape == (len(cases), 2, 64, 64, 3),
            "Missing pictures",
        )
    for i in range(8):
        for k in range(7):
            edit = Edit.decode(k)
            action = timed_commands(i, edit)
            ensure(
                apply(np.eye(8)[i], Edit.from_dict(edit.to_dict()))["commands"] == action.tolist(),
                "Tool changed timing",
            )
    return measure(xy, goals, cross, w)


def joint(correct, y, hit, ws, wg):
    """Average language success over phrases and geometry over starts independently."""
    by_code = np.eye(7)[y, :6]
    move = y < 6
    mass = (correct[:, None] * by_code)[move]
    true = mass.mean(0) @ hit.mean(0)
    phrase_draws = ws[:, move] @ mass / move.mean()
    motion_draws = wg @ hit
    return interval(true, (phrase_draws * motion_draws).sum(1))


def language(x, y, hit, ws, wg):
    """x has one row per rendering, one column per original phrase."""
    x = np.atleast_2d(x)
    ensure(
        x.ndim == 2 and x.shape[1] == len(y) and np.isin(x, np.arange(7)).all(),
        "Bad modifier decisions",
    )
    match = x == y
    correct = match.mean(0)
    table = np.zeros((7, 7), int)
    np.add.at(table, (np.broadcast_to(y, x.shape), x), 1)
    move = y < 6
    smooth = ((x % 2 == y % 2) & (x != 6)).mean(0)
    return dict(
        choices=x.tolist(),
        correct=int(match.sum()),
        n=int(match.size),
        exact=mean(correct, ws),
        exact_per_rendering=match.sum(1).tolist(),
        all_renderings=int(match.all(0).sum()),
        confusion=table.tolist(),
        pace=mean((x // 2 == y // 2).mean(0), ws),
        steady=mean(smooth[move], ws[:, move] / move.mean()),
        move=mean(correct[move], ws[:, move] / move.mean()),
        accepted_in_error=int((x[:, ~move] != 6).sum()),
        declined_in_error=int((x[:, move] == 6).sum()),
        joint=joint(correct, y, hit, ws, wg),
    )


def compare(predictions, y, w):
    result = {}
    for index, arm in ((slice(1, None), "voice"), (slice(None, 1), "writing")):
        effects = []
        for seed in fit.SEEDS:

            def hit(condition):
                x = predictions[fit.comparison(condition, seed)]
                return (x[index] == y).mean(0)

            effects.append(hit("both") - hit(arm))
        result[arm] = dict(
            seeds=list(fit.SEEDS),
            changes=[float(v.mean()) for v in effects],
            delta=mean(np.mean(effects, 0), w),
        )
    return result


def report(split):
    rows = lock.modifier_data.rows_for(split)
    y = np.array([i for _, i in rows])
    ws = strata(y, 123039)
    wg = strata(np.arange(sim.COUNT[split]) % 4, 123040)
    hit, geometry = rooms(split, wg)
    pred = {name: lock.read_predictions(split, name) for name in fit.RECIPES}
    models = {}
    for name, data in pred.items():
        models[name] = dict(
            text=language(data[0], y, hit, ws, wg), audio=language(data[1:], y, hit, ws, wg)
        )
    models.update(
        {
            name: dict(text=language(lock.agent_codes(split, name), y, hit, ws, wg))
            for name in AGENTS
        }
    )
    # Shift to the following class, keeping rendering, class size and within-class index.
    shift = np.arange(len(y)).reshape(7, -1)
    ensure(
        np.array_equal(y[shift], np.broadcast_to(np.arange(7)[:, None], shift.shape)),
        "Unexpected evaluation ordering",
    )
    mixed = pred[lock.PRIMARY][1:, np.roll(shift, -1, 0).ravel()]
    models["wrong"] = dict(audio=language(mixed, y, hit, ws, wg))
    models["default"] = dict(audio=language(np.full_like(mixed, 2), y, hit, ws, wg))
    return dict(
        geometry=geometry,
        phrases=rows,
        models=models,
        comparisons=compare(pred, y, ws),
        primary=lock.PRIMARY,
        draws=DRAWS,
        split=split,
    )


def run(write=False):
    lock.run()
    seen = set()
    for split in ("train", "balance", "dev", "test"):
        waves = lock.verify_inputs(split)
        ensure(not seen & waves, "Shared recording across partitions")
        seen.update(waves)
    for split in ("dev", "test"):
        result = report(split)
        target = DEST / (split + ".json")
        if write:
            DEST.mkdir(exist_ok=True, parents=True)
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        ensure(json.loads(target.read_text()) == json.loads(json.dumps(result)), "Scores changed")
        print(split, result["models"][lock.PRIMARY]["audio"]["exact"], result["comparisons"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
