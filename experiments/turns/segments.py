"""Choose fresh episodes before scoring a new image controller.

Start with the same upstream segments. Exclude sources used for selection
or testing at PAARBench seeds 0, 100, 200 or 300. Sample without replacement
by source within each shape, then choose one offset inside that source.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "benchmarks/paarbench"
FOLDER = HERE / "turns"
PANEL = FOLDER / "panel.json"
SHAPES = ("I", "square", "small_tee")
N = 50
SEED = 8471073
PILOT = 2
TEST = 9
BASE = 411903
DIMS = (PILOT + TEST) * N


def choose(shape, segments, prior):
    old = prior[shape]["cases"]
    if set(old) != {"0", "100", "200", "300"}:
        raise ValueError("Expected all four original cohorts")
    seen = {r["episode"] for source in old.values() for r in source}
    available = defaultdict(list)
    for j, row in enumerate(segments):
        episode = int(row["ep_idx"])
        if episode not in seen:
            available[episode].append(j)
    rng = random.Random(SEED + SHAPES.index(shape))
    selected = rng.sample(sorted(available), DIMS)
    ids = []
    for i, ep in enumerate(selected):
        j = rng.choice(available[ep])
        ids.append(
            dict(
                local=i % N,
                index=j,
                episode=ep,
                offset=int(segments[j]["offset"]),
                shared_episode=False,
                shared_segment=False,
                environment_seed=BASE + SHAPES.index(shape) * DIMS + i,
            )
        )
    return dict(available=len(available), targets=prior[shape]["sha256"], cases=ids)


def create():
    from experiments.paarbench.arena import read_segments

    earlier = json.loads((HERE / "segments.json").read_text())
    out = {}
    for name in SHAPES:
        segments, h = read_segments(name)
        if h != earlier[name]["sha256"]:
            raise ValueError("Unexpected upstream target file")
        out[name] = choose(name, segments, earlier)
    return dict(seed=SEED, pilot=PILOT, test=TEST, n=N, by_shape=out)


def panel():
    earlier = json.loads((HERE / "segments.json").read_text())
    data = json.loads(PANEL.read_text())
    meta = data.pop("by_shape")
    if meta.keys() != set(SHAPES) or data != dict(seed=SEED, pilot=PILOT, test=TEST, n=N):
        raise ValueError("Panel definition")
    for shape in SHAPES:
        x = meta[shape]
        cases = x["cases"]
        if len(cases) != DIMS or x["targets"] != earlier[shape]["sha256"]:
            raise ValueError("Panel size or parent")
        for key in ("episode", "index", "environment_seed"):
            now = {s[key] for s in cases}
            before = {s[key] for q in earlier[shape]["cases"].values() for s in q}
            if len(now) != DIMS or now & before:
                raise ValueError("Repeated " + key)
        for i, row in enumerate(cases):
            if (
                row["local"] != i % N
                or row["environment_seed"] != BASE + SHAPES.index(shape) * DIMS + i
                or not 0 <= row["index"] < 1000
                or row["shared_episode"]
                or row["shared_segment"]
            ):
                raise ValueError("Problem identifier")
    return meta


def sets(kind):
    if kind == "practice":
        return [(name, j) for name in SHAPES[:2] for j in range(PILOT)]
    if kind == "reserve":
        return [(name, j) for name in SHAPES for j in range(PILOT, PILOT + TEST)]
    raise ValueError(kind)


def short(name, j, fit):
    return f"{name}_g{j:02d}_s{fit}.json"


if __name__ == "__main__":
    data = create()
    if not PANEL.exists():
        FOLDER.mkdir(exist_ok=True, parents=True)
        with PANEL.open("x") as f:
            json.dump(data, f, indent=2)
        with PANEL.open("a") as f:
            f.write("\n")
    if data != json.loads(PANEL.read_text()):
        raise ValueError("Panel differs")
    print({k: v["available"] for k, v in panel().items()})
