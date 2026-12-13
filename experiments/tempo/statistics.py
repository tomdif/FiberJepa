"""Uncertainty over the sampled outline and camera pairs, conditional on three fits."""

from __future__ import annotations

import numpy as np

from experiments.replication.design import COUNT, errors
from experiments.transfer.design import ANGLE, HOLD, POSITION, SEEDS, STEPS
from experiments.transfer.records import require

from .design import (
    ARMS,
    BOOTSTRAP,
    CAPS,
    CONTRASTS,
    DRAWS,
    END,
    EXTRA,
    FACTORS,
    GROUPS,
    MARGINAL,
)

LEVEL = 1.0 - 0.05 / (len(CONTRASTS) + len(MARGINAL))


def grade(tasks, body, poses):
    """Grade post-command poses. Entry can lapse and restart the hold."""
    position, angle = errors(tasks, body, poses)
    ok = (position <= POSITION) & (angle <= ANGLE)
    sustained = np.lib.stride_tricks.sliding_window_view(ok, HOLD, axis=1).all(-1)
    first = np.where(ok.any(1), ok.argmax(1) + 1, -1)
    last = np.where(sustained.any(1), sustained.argmax(1) + HOLD, -1)
    return first, last


def validate(entry, finish, budget):
    require(
        entry.shape == finish.shape and entry.shape[:3] == (GROUPS, COUNT, len(SEEDS)),
        "Panel dimensions",
    )
    require(
        all(np.issubdtype(a.dtype, np.signedinteger) for a in (entry, finish)),
        "Expected integer outcomes",
    )
    require(
        ((entry == -1) | ((entry >= 1) & (entry <= budget))).all(),
        "First entry fell outside the episode",
    )
    require(
        ((finish == -1) | ((entry > 0) & (finish >= entry + HOLD - 1) & (finish <= budget))).all(),
        "Implausible completion",
    )


def value(x):
    return round(float(x), 7)


def intervals(values, levels, draws=DRAWS, seed=BOOTSTRAP):
    """One shared set of resamples. Do not treat tasks or fits as independent."""
    b, n = values.shape
    require(b >= 2 and n == len(levels) and np.isfinite(values).all(), "Bootstrap input")
    rng = np.random.Generator(np.random.PCG64(seed))
    boots = np.empty((draws, n), dtype=float)
    for start in range(0, draws, 1024):
        end = min(draws, start + 1024)
        count = end - start
        index = rng.integers(0, b, size=(count, b))
        ids = index + b * np.arange(count)[:, None]
        weights = np.bincount(ids.ravel(), minlength=count * b).reshape(count, b)
        boots[start:end] = weights @ values / b
    result = []
    for j, level in enumerate(levels):
        tail = (1.0 - level) / 2.0
        result.append([value(r) for r in np.quantile(boots[:, j], (tail, 1.0 - tail))])
    return result


def compare(delta):
    """Positive values favor the first arm. Axis zero is the pair."""
    pair = delta.mean((1, 2))
    return dict(
        gain_pp=value(delta.mean() * 100.0),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        ties=int((delta == 0).sum()),
        pair_wins=int((pair > 0).sum()),
        pair_losses=int((pair < 0).sum()),
        pair_ties=int((pair == 0).sum()),
        by_pair_pp=[value(v * 100.0) for v in pair],
        by_seed_pp=[value(v * 100.0) for v in delta.mean((0, 1))],
    )


def factorial(scores, j):
    """Within each start and fit, average the four matched on-minus-off pairs."""
    names = {tuple(bits): name for name, bits in FACTORS.items()}
    diff = []
    for bits, name in names.items():
        if bits[j]:
            off = (*bits[:j], 0, *bits[j + 1 :])
            diff.append(scores[name].astype(float) - scores[names[off]])
    require(len(diff) == 4, "Expected 2x2x2 design")
    return np.stack(diff).mean(0)


def describe(entry, finish, extra_entry, extra_finish):
    validate(entry, finish, STEPS)
    validate(extra_entry, extra_finish, CAPS[-1])
    require(
        entry.shape[3:] == (len(ARMS),) and extra_entry.shape[3:] == (len(EXTRA),),
        "Controller count",
    )
    scores = {name: finish[..., i] > 0 for i, name in enumerate(ARMS)}
    panels = {}
    curves = {}
    tests = {}
    bootstrap = []
    levels = []
    outputs = []

    def interval(stats, field, level, values):
        bootstrap.append(100.0 * values.mean((1, 2)))
        levels.append(level)
        outputs.append((stats, field))

    for j, arm in enumerate(ARMS):
        hit, end, solved = entry[..., j], finish[..., j], scores[arm]
        early = (hit > 0) & (hit <= END)
        stats = dict(
            n=hit.size,
            solved=int(solved.sum()),
            rate_pct=value(solved.mean() * 100.0),
            by_seed=[int(n) for n in solved.sum((0, 1))],
            by_pair=[int(n) for n in solved.sum((1, 2))],
            distinct_all_three=int(solved.all(2).sum()),
            distinct_none=int((~solved).all(2).sum()),
            never=int((hit < 0).sum()),
            late=int((hit > END).sum()),
            lost_hold=int((early & ~solved).sum()),
            first_histogram=np.bincount(hit.clip(0).ravel(), minlength=STEPS + 1).tolist(),
            finish_histogram=np.bincount(end.clip(0).ravel(), minlength=STEPS + 1).tolist(),
        )
        require(
            stats["solved"] + stats["never"] + stats["late"] + stats["lost_hold"] == stats["n"],
            "Miss accounting",
        )
        interval(stats, "interval95_pct", 0.95, solved)
        panels[arm] = stats
    for u, v in CONTRASTS:
        d = scores[u].astype(float) - scores[v]
        test = compare(d)
        interval(test, "interval_pp", LEVEL, d)
        tests[u + "__" + v] = test
    for j, name in enumerate(MARGINAL):
        d = factorial(scores, j)
        test = compare(d)
        interval(test, "interval_pp", LEVEL, d)
        tests["main__" + name] = test
    for j, (name, (base, keep, _)) in enumerate(EXTRA.items()):
        e, h = extra_entry[..., j], extra_finish[..., j]
        for arr, other in [(e, entry), (h, finish)]:
            require(
                np.array_equal(
                    np.where(arr <= keep, arr, -1),
                    np.where(
                        other[..., ARMS.index(base)] <= keep, other[..., ARMS.index(base)], -1
                    ),
                ),
                "Shared prefix outcomes",
            )
        limits = {}
        for cap in CAPS:
            hit = (h > 0) & (h <= cap)
            row = dict(
                n=h.size,
                solved=int(hit.sum()),
                rate_pct=value(hit.mean() * 100),
                all_three=int(hit.all(2).sum()),
                none=int((~hit).all(2).sum()),
                pairs_with_a_miss=int((~hit).any((1, 2)).sum()),
                by_seed=[int(x) for x in hit.sum((0, 1))],
            )
            interval(row, "interval95_pct", 0.95, hit)
            limits[str(cap)] = row
        curves[name] = dict(
            limits=limits,
            finish_histogram=np.bincount(h.clip(0).ravel(), minlength=1 + CAPS[-1]).tolist(),
        )
    results = intervals(np.stack(bootstrap, axis=1), levels)
    for (out, field), limits in zip(outputs, results, strict=True):
        out[field] = limits
    return dict(
        pairs=GROUPS,
        starts_per_pair=COUNT,
        distinct=GROUPS * COUNT,
        fits=list(SEEDS),
        steps=STEPS,
        hold=HOLD,
        estimates=panels,
        comparisons=tests,
        curves=curves,
        confidence=LEVEL,
        simultaneous_tests=len(tests),
        resamples=DRAWS,
        seed=BOOTSTRAP,
    )
