"""Verify the learned distance exhaustively, with a separate simulator-rule oracle."""

from __future__ import annotations

import argparse
from hashlib import sha256
from math import comb

import numpy as np

from fiberjepa import reflections, switches

from . import analysis, lights_fit, reference
from . import protocol as p


def oracle():
    """Evaluator only. OGBench 1.2.2 uses the center and orthogonal neighbors."""
    cells = np.stack(np.unravel_index(np.arange(24), (4, 6)), 1)
    return (np.abs(cells[:, None] - cells).sum(-1) <= 1).astype(np.uint8)


def spearman(hist):
    """Compute tied midranks directly from the joint histogram."""
    x = np.asarray(hist, dtype=float)

    def rank(freq):
        return np.cumsum(freq) - 0.5 * freq - 0.5 * freq.sum()

    a = rank(x.sum(1))
    b = rank(x.sum(0))
    den = np.sqrt(((a**2) @ x.sum(1)) * ((b**2) @ x.sum(0)))
    return round(float((a @ x @ b) / den), 12)


def integrity(m, planner, actions):
    k = len(actions)
    eye = np.eye(k)
    start = lights_fit.encode(np.zeros(k), m["basis"])
    stops = lights_fit.encode(actions, m["basis"])
    np.testing.assert_array_equal(planner.presses(start, stops), eye)
    np.testing.assert_allclose(start @ m["operators"], stops, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        m["basis"] @ m["operators"] @ m["basis"].T,
        eye * (1.0 - 2.0 * actions[:, None, :]),
        rtol=0,
        atol=1e-9,
    )
    # No assumption on latent orientation in the compiler.
    random = np.random.default_rng(228731)
    rot = np.linalg.qr(random.normal(size=(k, k)))[0]
    changed = switches.discover(rot.T @ m["operators"] @ rot)
    np.testing.assert_array_equal(changed.signature, planner.signature)
    np.testing.assert_allclose(abs((planner.basis.T @ rot) @ changed.basis), eye, atol=1e-8, rtol=0)
    plans = []
    for depth in range(k + 1):
        subset = np.sort(random.choice(k, depth, replace=False))
        initial = random.integers(0, 2, size=k)
        terminal = initial ^ (actions[subset].sum(0, dtype=int) % 2)
        x, y = lights_fit.encode([initial, terminal], m["basis"])
        v = x.copy()
        for j in random.permutation(subset):
            v = v @ m["operators"][j]
        np.testing.assert_allclose(v, y, atol=1e-9, rtol=0)
        older = reflections.solve(m["operators"], x, y)
        p.check(older == tuple(subset), "Different search result")
        for model, left, right in ((planner, x, y), (changed, x @ rot, y @ rot)):
            pred = model.presses(left, right)
            np.testing.assert_array_equal(np.flatnonzero(pred), subset)
            np.testing.assert_array_equal(pred, model.coordinates(left) ^ model.coordinates(right))
        plans.append(
            dict(
                depth=depth, start=initial.tolist(), goal=terminal.tolist(), presses=subset.tolist()
            )
        )
    return plans


def exhaustive(events, planner, truth, batch=65536):
    k = len(truth)
    n = 1 << k
    p.check(k == 24 and batch >= 1, "Incorrect range")
    table = np.zeros((k + 1, k + 1), np.int64)
    distances = table.copy()
    wrong = np.zeros(5, np.int64)
    zero = lights_fit.encode(np.zeros(k), events["basis"])
    old = switches.binary_inverse(events["bit_change"])
    h = sha256()
    for offset in range(0, n, batch):
        ids = np.arange(offset, min(n, offset + batch), dtype=np.uint32)
        subset = ((ids[:, None] >> np.arange(k, dtype=np.uint32)) & 1).astype(np.uint8)
        # Generate a board difference from the independent rule. Only the
        # mixed real vectors below are passed to the newly compiled predictor.
        diff = switches.parity(subset, truth)
        raw = lights_fit.encode(diff, events["basis"])
        chosen = planner.presses(raw, zero)
        direct = switches.parity(diff, old)
        bad = (chosen != subset).any(1)
        depth = subset.sum(1, dtype=np.int32)
        estimate = chosen.sum(1, dtype=np.int32)
        visible = diff.sum(1, dtype=np.int32)
        hit = ~(switches.parity(chosen, truth) != diff).any(1)
        first = np.argmax(chosen, axis=1)
        optimal = np.where(
            depth == 0, estimate == 0, (estimate > 0) & (subset[np.arange(len(first)), first] > 0)
        )
        wrong += np.array(
            [
                bad.sum(),
                (depth != estimate).sum(),
                (~hit).sum(),
                (~optimal).sum(),
                (direct != subset).any(1).sum(),
            ]
        )
        for hist, col in ((table, visible), (distances, estimate)):
            hist += np.bincount(depth * (k + 1) + col, minlength=hist.size).reshape(hist.shape)
        h.update(np.packbits(chosen, axis=1, bitorder="little").tobytes())
        if offset % (1 << 21) == 0:
            print("Compared", offset + len(ids), "of", n, wrong.tolist(), flush=True)
    counts = [comb(k, d) for d in range(k + 1)]
    np.testing.assert_array_equal(table.sum(0), counts)
    np.testing.assert_array_equal(table.sum(1), counts)
    np.testing.assert_array_equal(distances.sum(0), counts)
    fields = ["entire_set", "distance", "missed_goal", "first_or_stop", "direct_set"]
    return dict(
        positions=n,
        nontrivial=n - 1,
        errors=dict(zip(fields, wrong.tolist(), strict=True)),
        predicted_sets_sha256=h.hexdigest(),
        counts=counts,
        presses_rank=spearman(distances),
        visible_rank=spearman(table),
        visible_by_depth=table.tolist(),
        predicted_by_depth=distances.tolist(),
    )


def run(write=False):
    events, meta = lights_fit.verify()
    space = switches.discover(events["operators"])
    truth = oracle()
    np.testing.assert_array_equal(events["bit_change"], truth)
    np.testing.assert_array_equal(
        switches.parity(switches.binary_inverse(truth), truth), np.eye(len(truth))
    )
    cases = integrity(events, space, truth)
    scores = exhaustive(events, space, truth)
    print("Errors", scores["errors"], "ranks", scores["presses_rank"], scores["visible_rank"])
    doc = dict(
        weights=meta["model"],
        source=p.digest(__file__),
        method=p.digest(switches.__file__),
        trained_changes=meta["train"],
        signatures=space.signature.tolist(),
        rotation_seed=228731,
        checks=cases,
        **scores,
    )
    analysis.save(reference.DIR / "distance.json", doc, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    run(q.parse_args().write)
