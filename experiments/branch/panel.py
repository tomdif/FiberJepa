"""Source-separated PushObj cohorts and identical public population checks."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from experiments.paarbench.arena import SEEDS, SHAPES, N, cases, read_segments
from experiments.turns.segments import panel as older

SEED = 2520493
FIRST = 722101
GROUPS = (8, 8, 8, 8, 1, 1, 1)
HERE = Path(__file__).resolve().parents[2] / "benchmarks/paarbench"
LOCATION = HERE / "branch/panel.json"


def prior():
    old = json.loads((HERE / "segments.json").read_text())
    turns = older()
    all_used = {}
    for shape in SHAPES:
        used = [r for g in old[shape]["cases"].values() for r in g]
        if shape in turns:
            used += turns[shape]["cases"]
        all_used[shape] = used
    return old, all_used


def draw():
    old, used = prior()
    result = {}
    for j, shape in enumerate(SHAPES):
        seg, h = read_segments(shape)
        if h != old[shape]["sha256"] or any(
            list(cases(seg, s)) != old[shape]["cases"][str(s)] for s in (0, *SEEDS)
        ):
            raise ValueError("Changed population")
        prev = {r["episode"] for r in used[shape]}
        pool = defaultdict(list)
        for k, item in enumerate(seg):
            ep = int(item["ep_idx"])
            if ep not in prev:
                pool[ep].append(k)
        rng = random.Random(SEED + j)
        ids = []
        for i, ep in enumerate(rng.sample(sorted(pool), N * GROUPS[j])):
            k = rng.choice(pool[ep])
            ids.append(
                dict(
                    local=i % N,
                    index=k,
                    episode=ep,
                    offset=int(seg[k]["offset"]),
                    shared_episode=False,
                    shared_segment=False,
                    environment_seed=FIRST + j * 1000 + i,
                )
            )
        result[shape] = dict(available=len(pool), targets=h, cases=ids)
    return dict(seed=SEED, n=N, by_shape=result)


def validate(table):
    old, used = prior()
    pop = table["by_shape"]
    if table != dict(seed=SEED, n=N, by_shape=pop) or tuple(pop) != SHAPES:
        raise ValueError("Panel header")
    for j, shape in enumerate(SHAPES):
        rec = pop[shape]
        n = GROUPS[j] * N
        ids = rec["cases"]
        if len(ids) != n or rec["available"] < n or rec["targets"] != old[shape]["sha256"]:
            raise ValueError("Population or digest")
        for key in ("episode", "index", "environment_seed"):
            here = {r[key] for r in ids}
            if len(here) != n or here & {r[key] for r in used[shape]}:
                raise ValueError("Reused " + key)
        for i, r in enumerate(ids):
            if (
                r["local"] != i % N
                or not 0 <= r["index"] < 1000
                or r["shared_episode"]
                or r["shared_segment"]
                or r["environment_seed"] != FIRST + j * 1000 + i
            ):
                raise ValueError("Wrong assignment")
    return pop


def batches(kind):
    original = json.loads((HERE / "segments.json").read_text())
    if kind in ("pilot", "smoke"):
        for shape in SHAPES[: 1 if kind == "smoke" else 4]:
            yield shape, 0, original[shape]["cases"]["0"]
        if kind == "pilot":
            t = older()
            for shape in ("I", "square"):
                yield shape, 0, t[shape]["cases"][:N]
    elif kind == "public":
        for shape in SHAPES:
            for s in SEEDS:
                yield shape, s, original[shape]["cases"][str(s)]
    elif kind == "fresh":
        pop = validate(json.loads(LOCATION.read_text()))
        for shape in SHAPES:
            ids = pop[shape]["cases"]
            for j in range(0, len(ids), N):
                yield shape, j // N, ids[j : j + N]
    else:
        raise ValueError(kind)


def filename(shape, group, fit):
    return f"{'plus' if shape == '+' else shape}_g{group:03d}_s{fit}.json"


if __name__ == "__main__":
    table = draw()
    if not LOCATION.exists():
        LOCATION.parent.mkdir(parents=True, exist_ok=True)
        with LOCATION.open("x") as f:
            json.dump(table, f, indent=2)
            f.write("\n")
    if json.loads(LOCATION.read_text()) != table:
        raise ValueError("Draw changed")
    print({s: r["available"] for s, r in validate(table).items()})
