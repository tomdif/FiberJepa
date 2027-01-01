"""Timing transfer across matched views, unseen durations and a sideways excursion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import clock

from ..packing import analysis as stats
from ..packing import protocol as p
from . import clock_features as features
from . import clock_fit as fit
from . import clock_reaches as trials
from . import tempo_scoring as timing

OUT = Path("benchmarks/multimodal/scores/clock")
DRAWS = 20000
SEED = 7459302


def rounded(x):
    return round(float(x), 6)


def paired(a, b, multiplier=100):
    d = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) * multiplier
    p.check(d.ndim == 2 and len(d) == 128 and np.isfinite(d).all(), "Unpaired comparison")
    d = d.mean(1)
    w = np.random.default_rng(SEED).multinomial(len(d), np.full(len(d), 1.0 / len(d)), size=DRAWS)
    means = w @ d / len(d)
    return dict(
        mean=rounded(d.mean()), ci95=np.round(np.quantile(means, [0.025, 0.975]), 6).tolist()
    )


def audit():
    table = []
    data = []
    checks = []
    for j, seed in enumerate(trials.seeds()):
        path = trials.file(j)
        mark = trials.receipt(j)
        p.check(mark == json.loads(path.with_suffix(".json").read_text()), "Replay")
        checks.append(mark)
        d = trials.load(j)
        data.append(d["arm"])
        for m, tag in enumerate(("reference", "pace", "arc")):
            truth = timing.motions(dict(arm=d["arm"][m], route=d["route"]))
            n = trials.duration_targets(j, tag)
            for k in range(6):
                table.append(
                    dict(
                        physical=tag,
                        index=j,
                        seed=seed,
                        profile=k,
                        duration=int(n[k]),
                        azimuth=rounded(d["pose"][0]),
                        elevation=rounded(d["pose"][1]),
                        distance_m=rounded(d["pose"][2]),
                        side=int(d["sign"]),
                        **{a: rounded(x[k]) for a, x in truth.items()},
                    )
                )
    all_records = np.stack(data)
    p.check(len(set(p.key(row[0, 0, 0]) for row in all_records)) == trials.N, "Repeated arm start")
    arms = {}
    for name, (mode, _) in trials.VIEWS.items():
        x = all_records[:, mode, :, trials.old.WARM :, 12:15]
        a = features.read(name)
        np.testing.assert_allclose(
            a["xyz"], clock.fractions(clock.changes(x)[0]), rtol=0, atol=1e-12
        )
        for sensor in ("xyz", "wrist", "wrist_power"):
            k = sensor, mode
            np.testing.assert_array_equal(a[sensor], arms.setdefault(k, a[sensor]))
    results = dict(
        replays=checks,
        commands=sum(c["commands"] for c in checks),
        frames=sum(c["frames"] for c in checks),
        proposals=sum(18 * int(c["recomputed"]) for c in checks),
        starts=len(data),
    )
    for mode in ("reference", "pace", "arc"):
        subset = [r for r in table if r["physical"] == mode]
        rms = np.array([r["rms"] for r in subset]).reshape(-1, 6)
        peak = np.array([r["peak"] for r in subset]).reshape(-1, 6)
        dist = np.array([r["endpoint"] for r in subset])
        results[mode] = dict(
            total=len(dist),
            within_5=int((dist <= 5.0).sum()),
            maximum_mm=rounded(dist.max()),
            reduced_rms=(rms[:, ::2] > rms[:, 1::2]).sum(0).tolist(),
            increased_peak=(peak[:, ::2] < peak[:, 1::2]).sum(0).tolist(),
        )
    return table, results


def durations(split):
    if split in features.OLD:
        return np.tile(np.repeat(clock.TIMES, 2), (128, 1))
    return np.stack([trials.duration_targets(j, split) for j in range(trials.N)])


def report(write=False):
    torch.set_num_threads(1)
    info = dict(lock=trials.verify(), seed=SEED, draws=DRAWS, tables={}, scores={}, paired={})
    samples, info["physical"] = audit()
    scores, guesses, relative = [], [], []
    codes = np.arange(6)
    held = np.array([1, 5])
    performance = {}
    for part in ("new", "turn", *features.NEW):
        n = durations(part)
        each = performance[part] = {}
        results = info["scores"][part] = {}
        predictions = fit.decisions(part)
        info.setdefault("chords", {})[part] = p.digest(features.FOLDER / (part + ".npz"))
        for name, z in predictions.items():
            p.check(
                z.duration.shape == n.shape
                and np.isfinite(z.shape).all()
                and np.isfinite(z.duration).all(),
                "Invalid estimate",
            )
            hit = z.code == codes
            error = np.abs(z.duration - n)
            each[name] = (hit, error)
            summary = dict(
                solved=int(hit.sum()),
                missing=int(hit[:, held].sum()),
                n=hit.size,
                by_profile=hit.sum(0).tolist(),
                speed=int((z.code // 2 == codes // 2).sum()),
                style=int(((z.code < 6) & (z.code % 2 == codes % 2)).sum()),
                duration_mae=rounded(error.mean()),
                duration_median=rounded(np.median(error)),
                duration_p95=rounded(np.quantile(error, 0.95)),
                within_one=int((error <= 1).sum()),
                rmse_shape=rounded(np.sqrt(((z.shape - codes % 2) ** 2).mean())),
            )
            results[name] = summary
            scores.append(
                dict(
                    split=part,
                    method=name,
                    **{k: v for k, v in summary.items() if k != "by_profile"},
                    **{f"code_{i}": v for i, v in enumerate(summary["by_profile"])},
                )
            )
        for j in range(len(n)):
            for i in codes:
                guesses.append(
                    dict(
                        split=part,
                        index=j,
                        requested=i,
                        active_ticks=n[j, i],
                        **{k: int(v.code[j, i]) for k, v in predictions.items()},
                    )
                )
                relative.append(
                    dict(
                        split=part,
                        index=j,
                        requested=i,
                        active_ticks=n[j, i],
                        **{
                            k + s: rounded(getattr(predictions[k], attr)[j, i])
                            for k in (
                                "shared",
                                "shared_wrist",
                                "raw",
                                "absolute",
                                "no_power",
                                "camera",
                            )
                            for s, attr in (("_ticks", "duration"), ("_shape", "shape"))
                        },
                    )
                )
        detail = each["shared"][0]
        print(
            part,
            "shared",
            detail.sum(),
            detail[:, held].sum(),
            "absolute",
            each["absolute"][0].sum(),
            each["absolute"][0][:, held].sum(),
            "ticks",
            results["shared"]["duration_mae"],
            flush=True,
        )

    both = performance["both"]
    a, ax = both["shared"]
    for baseline, (b, bx) in both.items():
        if baseline == "shared":
            continue
        good = a[:, held]
        other = b[:, held]
        info["paired"][baseline] = dict(
            held_points=paired(good, other),
            points=paired(a, b),
            only_first=int((good & ~other).sum()),
            only_second=int((other & ~good).sum()),
            duration_saved=paired(bx, ax, 1),
        )
    info["primary"] = info["paired"]["absolute"]["held_points"]
    info["changes"] = {}
    for left, right in (
        ("angle", "reference"),
        ("pace", "reference"),
        ("both", "angle"),
        ("both", "pace"),
        ("arc", "both"),
    ):
        x, y = [performance[k]["shared"][0] for k in (left, right)]
        info["changes"][left + "_minus_" + right] = dict(
            all=paired(x, y), missing=paired(x[:, held], y[:, held])
        )
    print("primary", info["primary"])
    for label, table in [
        ("records", samples),
        ("totals", scores),
        ("choices", guesses),
        ("coordinates", relative),
    ]:
        dest = OUT / f"{label}.csv"
        stats.save(dest, stats.csv_text(table), write)
        info["tables"][label] = p.digest(dest)
    stats.save(OUT / "summary.json", info, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    report(**vars(q.parse_args()))
