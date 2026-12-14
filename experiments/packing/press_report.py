"""Score RGB-to-RGB arm control against the original environments and held-out states."""

from __future__ import annotations

import argparse
import json

import numpy as np

from fiberjepa import switch_vision as optical
from fiberjepa import switches

from . import analysis as stats
from . import (
    distance,
    lights_fit,
    lights_study,
    press,
    reference,
)
from . import event_fit as fit
from . import press_study as study
from . import protocol as p


def score_episode(r, name, g, t, i, sensors):
    a, b, order, order_b = sensors
    inv = switches.binary_inverse(distance.oracle())

    def encode(x):
        return switches.parity(x, inv)

    events = np.vstack((lights_fit.switches(r["initial"])[0], r["after"]))
    positions = encode(events)
    goal = encode(r["goal"])
    flips = positions[1:] ^ positions[:-1]
    p.check((flips.sum(1) == 1).all(), "Multiple switch responses")
    actual = positions[np.searchsorted(r["when"], r["attempt"], side="right")]
    remaining = actual ^ goal
    # The action order assignment below is for independent scoring only.
    original = switches.parity(r["goal_votes"] < 0, b.inverse)[order_b]
    estimated = switches.parity(r["evidence"] < 0, a.inverse)[:, order]
    targets = r["target"][:, order]
    latent = estimated ^ targets
    move = np.argsort(order)[r["move"]]
    idx = np.arange(len(move))
    p.check(latent[idx, move].all(), "Move outside the inferred plan")
    active = np.searchsorted(r["attempt"], r["when"] - 1, side="right") - 1
    event_choice = move[active]
    intended = flips[np.arange(len(flips)), event_choice]
    per = np.bincount(active, minlength=len(move))
    norm = remaining[0].sum()
    right = remaining[idx, move]
    exact = (latent == remaining).all(1)
    board = (estimated == actual).all(1)
    p.check(not r["solved"] or r["count"] >= norm, "Impossible solution length")
    return dict(
        method=name,
        group=g,
        task=t,
        index=i,
        reset=int(r["seed"]),
        start=p.key(r["initial"], r["goal"]),
        observations=p.key(r["goal_image"], r["rgb"][0]),
        solved=int(r["solved"]),
        commands=int(r["length"]),
        actions=p.key(r["actions"]),
        minimum=int(norm),
        events=int(r["count"]),
        shortest=int(r["solved"] and r["count"] == norm),
        extra=int(r["count"] - norm) if r["solved"] else "",
        attempts=int(r["attempts"]),
        misses=int((per == 0).sum()),
        duplicate=int((per > 1).sum()),
        off_target=int((~intended).sum()),
        rejected=int(r["rejected"]),
        branches=int(r["branches"]),
        views=int(r["views"]),
        start_error=int(not board[0]),
        goal_error=int(not np.array_equal(original, goal)),
        initial_plan_error=int(not exact[0]),
        first_move_error=int(not right[0]),
        board_errors=int((~board).sum()),
        wrong_goal=int((targets != goal).any(1).sum()),
        plan_errors=int((~exact).sum()),
        bad_moves=int((~right).sum()),
    )


def scores(rows):
    names = (
        "solved",
        "commands",
        "minimum",
        "events",
        "attempts",
        "shortest",
        "misses",
        "duplicate",
        "off_target",
        "rejected",
        "branches",
        "views",
        "start_error",
        "goal_error",
        "initial_plan_error",
        "first_move_error",
        "board_errors",
        "wrong_goal",
        "plan_errors",
        "bad_moves",
    )
    return dict(
        n=len(rows),
        **{k: sum(r[k] for r in rows) for k in names},
        mean_commands=sum(r["commands"] for r in rows) / len(rows),
        max_commands=max(r["commands"] for r in rows),
        extra_on_success=sum(r["extra"] for r in rows if r["solved"]),
        trials_branched=sum(r["branches"] > 0 for r in rows),
        initial_plan_correct_solved=sum(not r["initial_plan_error"] and r["solved"] for r in rows),
        initial_plan_wrong_solved=sum(r["initial_plan_error"] and r["solved"] for r in rows),
    )


def contrast(left, right):
    for k in (
        "start",
        "observations",
        "minimum",
        "initial_plan_error",
        "start_error",
        "goal_error",
    ):
        p.check([r[k] for r in left] == [r[k] for r in right], "Mismatch " + k)

    def gap(key):
        return np.array([a[key] - b[key] for a, b in zip(left, right, strict=True)])

    result = {}
    for name, values in (
        ("success_points", 100 * gap("solved")),
        ("saved", -gap("commands")),
        ("shortest_points", 100 * gap("shortest")),
        ("avoided_bad_moves", -gap("bad_moves")),
    ):
        result[name] = dict(
            **stats.uncertainty(values, 80),
            better=int((values > 0).sum()),
            worse=int((values < 0).sum()),
        )
    result["identical"] = sum(
        a["actions"] == b["actions"] for a, b in zip(left, right, strict=True)
    )
    return result


def report(write=False):
    state = lights_fit.verify()[0]
    a, b = (fit.load(k)[0] for k in fit.RIGS)
    order_a, order_b = (optical.correspondence(state["pose"], m.pose[:, :3]) for m in (a, b))
    sensors = a, b, order_a, order_b
    np.testing.assert_array_equal(optical.correspondence(a.pose, b.pose)[order_a], order_b)
    out = dict(
        lock=study.verify(),
        draws=stats.DRAWS,
        seed=stats.SEED,
        models={},
        receipts={},
        contrasts={},
    )
    table = {m: [] for m in press.METHODS}
    for t in range(1, 6):
        for g in p.GROUPS:
            prev, _ = lights_study.read(("fiber", g, t))
            for m in press.METHODS:
                key = m, g, t
                d = study.read(*key)
                _, h, x, y = study.paths(*key)
                for receipt, prop in ((x, False), (y, True)):
                    p.check(
                        json.loads(receipt.read_text()) == study.stamp(d, h, prop),
                        "Missing independent check",
                    )
                out["receipts"].setdefault(m, []).append([p.digest(path) for path in (h, x, y)])
                for k in ("seed", "initial", "goal"):
                    np.testing.assert_array_equal(prev[k], d[k])
                table[m].extend(
                    score_episode(r, *key, i, sensors) for i, r in enumerate(study.unpack(d))
                )
    for m, rows in table.items():
        p.check(
            len({r["start"] for r in rows}) == 400 and len(out["receipts"][m]) == 40, "Coverage"
        )
        data = dict(all=scores(rows), tasks=[scores(rows[i : i + 80]) for i in range(0, 400, 80)])
        out["models"][m] = data
        if m != "carry":
            out["contrasts"][m] = contrast(table["carry"], rows)
        print(m, *[v["solved"] for v in data["tasks"]], data["all"])
    out["primary"] = out["contrasts"]["single"]["success_points"]
    print(out["primary"])
    path = reference.DIR / "press_results"
    stats.save(path.with_suffix(".csv"), stats.csv_text(sum(table.values(), [])), write)
    out["trials"] = p.digest(path.with_suffix(".csv"))
    stats.save(path.with_suffix(".json"), out, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    report(q.parse_args().write)
