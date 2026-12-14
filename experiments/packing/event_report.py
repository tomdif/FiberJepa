"""Reconstruct every optical query, match action axes and resample entire games."""

from __future__ import annotations

import argparse

import numpy as np

from fiberjepa import event_history as history
from fiberjepa import switch_vision as visual
from fiberjepa import switches

from . import analysis, distance, lights_fit, reference
from . import event_capture as source
from . import event_fit as fit
from . import protocol as p

METHODS = history.METHODS
TASKS = ("cross_camera", "a_to_state", "b_to_state", "wrong_order")
DRAWS = 20000
SEED = 5047831


def read(test, name, reference_table):
    model, _ = fit.load(name)
    path = source.FULL if test else source.DEV
    with np.load(path, allow_pickle=False) as pack:
        d = {k[2:]: pack[k] for k in pack if k.startswith(name + "_")}
    ids = d["index"]
    same = fit.adjacent(ids)
    n = len(ids)
    start, stop, step = (
        (source.START + fit.RIGS.index(name), source.END, 2)
        if test
        else (*fit.frames.GROUPS["dev_" + name][:2], 1)
    )
    episodes = ids // lights_fit.LENGTH
    np.testing.assert_array_equal(np.unique(episodes), np.arange(start, stop, step))
    p.check(
        d["truth"].shape == d["votes"].shape == (n, 2, 24)
        and d["truth"].dtype == bool
        and d["pictures"].shape == (32,)
        and d["repeat"].shape == (n, 2)
        and d["command"].shape == d["press"].shape == (n,)
        and d["positions"].shape == (n, 2)
        and d["pictures"].any(),
        "Fields",
    )
    np.testing.assert_array_equal(d["press"], history.recognize(model, d["positions"]))
    p.check(np.all((d["command"] >= 0) & (d["command"] < 24)), "Event IDs")
    true = d["truth"]
    np.testing.assert_array_equal(true[1:, 0][same], true[:-1, 1][same])
    np.testing.assert_array_equal(true[:, 0] ^ true[:, 1], np.eye(24, dtype=bool)[d["command"]])
    order = visual.correspondence(reference_table["pose"], model.pose[:, :3])
    correct = d["press"] == order[d["command"]]
    p.check(
        np.array_equal(
            np.sort(2 ** np.arange(24) @ model.flips[order]),
            np.sort(2 ** np.arange(24) @ distance.oracle()),
        ),
        "Different learned effect patterns",
    )
    groups = np.split(np.arange(n), np.flatnonzero(~same) + 1)
    result = dict(
        events=n,
        episodes=len(groups),
        frames=d["pictures"].tobytes().hex(),
        reused=int(d["repeat"].sum()),
        wrong_contacts=int((~correct).sum()),
        missing_at_contact=int((d["votes"][:, 1] == 0).any(-1).sum()),
        methods={},
    )
    predictions = {}
    for m in METHODS:
        pred, evidence = history.track(model, d["votes"], d["press"], same, m)
        predictions[m] = pred
        matches = (pred[..., order] == true).all(-1)
        result["methods"][m] = dict(
            before=int(matches[:, 0].sum()),
            after=int(matches[:, 1].sum()),
            perfect_episodes=int(sum(matches[r].all() for r in groups)),
            tied_after=int((evidence[:, 1] == 0).any(-1).sum()),
        )
    return result, model, order, predictions, groups, d


def outcomes(actual, estimated):
    if (
        actual.shape != estimated.shape
        or actual.ndim != 2
        or actual.shape[1] != 24
        or actual.dtype != bool
        or estimated.dtype != bool
    ):
        raise ValueError("Expected bit sets")
    required = actual.sum(1)
    length = estimated.sum(1)
    selected = np.argmax(estimated, axis=1)
    good = np.where(
        required == 0, length == 0, (length > 0) & actual[np.arange(len(actual)), selected]
    )
    # Check final board by applying the predicted set in the evaluator's wiring.
    hit = (
        switches.parity(estimated, distance.oracle()) == switches.parity(actual, distance.oracle())
    ).all(1)
    exact = (actual == estimated).all(1)
    np.testing.assert_array_equal(hit, exact)
    return dict(
        exact=exact, first=good, length=length == required, error=(actual ^ estimated).sum(1)
    )


def pack_bits(x):
    return (x.astype(np.uint32) @ (2 ** np.arange(24, dtype=np.uint32))).tolist()


def combine(a, b, m, task, stage):
    _, left, la, pa, ga, da = a
    _, right, rb, pb, gb, db = b
    # The cameras can communicate using only the mutual wrist association.
    match = visual.correspondence(left.pose, right.pose)
    np.testing.assert_array_equal(match[la], rb)
    result = []
    counts = []
    for row, (u, v) in enumerate(zip(ga, gb, strict=True)):
        length = min(len(u), len(v))
        u, v = u[:length], v[:length]
        A = pa[m][u, stage]
        B = pb[m][v, stage]
        answer_a = da["truth"][u, stage]
        answer_b = db["truth"][v, stage]
        target = answer_a ^ answer_b
        if task in ("cross_camera", "wrong_order"):
            perm = match if task == "cross_camera" else np.roll(match, 1)
            guess = visual.plan(A, B, perm)[:, la]
        elif task == "a_to_state":
            guess = A[:, la] ^ answer_b
        elif task == "b_to_state":
            guess = B[:, rb] ^ answer_a
        else:
            raise ValueError(task)
        got = outcomes(target, guess)
        counts.append([length, *(int(x.sum()) for x in got.values())])
        result.append(
            dict(
                pair=row,
                ids_a=da["index"][u].tolist(),
                ids_b=db["index"][v].tolist(),
                solution=pack_bits(target),
                estimate=pack_bits(guess),
            )
        )
    return np.asarray(counts), result


def metrics(table):
    n, e, f, l, c = map(int, table.sum(0))
    return dict(
        total=n,
        exact=e,
        first=f,
        length=l,
        error=c,
        macro_pct=round(float(np.mean(table[:, 1] / table[:, 0])) * 100, 7),
        perfect_pairs=int((table[:, 0] == table[:, 1]).sum()),
        by_pair=table.tolist(),
    )


def compare(x, y):
    np.testing.assert_array_equal(x[:, 0], y[:, 0])
    change = 100 * (x[:, 1] - y[:, 1]) / x[:, 0]
    rng = np.random.default_rng(SEED)
    sampled = change[rng.integers(len(x), size=(DRAWS, len(x)))].mean(axis=1)
    return dict(
        mean=round(float(change.mean()), 7),
        ci95=np.quantile(sampled, [0.025, 0.975]).round(7).tolist(),
        better=int((change > 0).sum()),
        worse=int((change < 0).sum()),
    )


def panel(test, out, truth):
    a = read(test, "a", truth)
    b = read(test, "b", truth)
    name = "test" if test else "development"
    panel = dict(
        a=a[0], b=b[0], after={}, before={}, archive=p.digest(source.FULL if test else source.DEV)
    )
    for phase, section in enumerate(("before", "after")):
        for task in TASKS:
            counts = {}
            result = {}
            for method in METHODS:
                data, raw = combine(a, b, method, task, phase)
                counts[method] = data
                result[method] = metrics(data)
                if test and phase == 1 and task == "cross_camera":
                    for s in raw:
                        for k in range(len(s["solution"])):
                            out.append(
                                dict(
                                    method=method,
                                    pair=s["pair"],
                                    a=s["ids_a"][k],
                                    b=s["ids_b"][k],
                                    required=s["solution"][k],
                                    predicted=s["estimate"][k],
                                )
                            )
            panel[section][task] = dict(
                conditions=result,
                carry_minus={
                    m: compare(counts["carry"], x) for m, x in counts.items() if m != "carry"
                },
            )
    primary = panel["after"]["cross_camera"]
    print(
        name,
        {m: (r["exact"], r["total"]) for m, r in primary["conditions"].items()},
        primary["carry_minus"]["single"],
    )
    return panel


def report(development=False, write=False):
    lock = source.verify()
    truth = lights_fit.verify()[0]
    np.testing.assert_array_equal(truth["bit_change"], distance.oracle())
    rows = []
    dev = panel(False, rows, truth)
    if development:
        return dev
    test = panel(True, rows, truth)
    result = dict(
        lock=lock,
        draws=DRAWS,
        seed=SEED,
        columns=["questions", "exact", "first", "length", "symmetric_difference"],
        development=dev,
        test=test,
        primary=test["after"]["cross_camera"]["carry_minus"]["single"],
    )
    dest = reference.DIR / "sensors_results"
    analysis.save(dest.with_suffix(".csv"), analysis.csv_text(rows), write)
    result["trials"] = p.digest(dest.with_suffix(".csv"))
    analysis.save(dest.with_suffix(".json"), result, write)
    return result


if __name__ == "__main__":
    p0 = argparse.ArgumentParser(description=__doc__)
    p0.add_argument("--write", action="store_true")
    p0.add_argument("--development", action="store_true")
    report(**vars(p0.parse_args()))
