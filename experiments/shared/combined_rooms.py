"""Draw new long routes and verify every solution in the native simulator."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .combined_push import HOME, store
from .transcript import check, emit, sha

SEEDS = {"tworoom": 64850183, "fourroom": 38161852}
GROUPS = {
    "tworoom": ("vertical_near", "vertical_far", "horizontal_near", "horizontal_far"),
    "fourroom": ("top", "bottom", "left", "right"),
}
BUDGET = {"tworoom": 90, "fourroom": 210}
PER = 128


def route(task, rng, j, reverse):
    if task == "tworoom":
        door = int(rng.integers(35, 82))
        if j % 2:
            door = 224 - door

        def far():
            return rng.uniform(139, 193) if door < 112 else rng.uniform(31, 85)

        points = [
            [rng.uniform(42, 91), far()],
            [94, door],
            [130, door],
            [rng.uniform(133, 182), far()],
        ]
        speed = 5.0
    else:
        # Start and goal are neighboring quadrants. The door separating
        # them is closed, leaving only the three-door route around the wall.
        points = [
            [rng.uniform(64, 92), rng.uniform(30, 84)],
            [56, 96],
            [56, 128],
            [96, 168],
            [128, 168],
            [168, 128],
            [168, 96],
            [rng.uniform(132, 160), rng.uniform(30, 84)],
        ]
        if j % 2:
            points = [[x, 224 - y] for x, y in points]
        speed = 2.5
        door = j
    nodes = np.asarray(points)
    if j >= 2:
        nodes = nodes[:, ::-1]
    if reverse:
        nodes = nodes[::-1]
    nodes = nodes.astype(np.float32)
    delta = np.diff(nodes.astype(np.float64), axis=0)
    ticks = np.ceil(np.abs(delta).max(-1) / speed).astype(int)
    path = np.repeat(delta / (speed * ticks[:, None]), ticks, 0).astype(np.float32)
    return dict(
        kind=GROUPS[task][j],
        seed=int(rng.integers(1, 2**31)),
        door=door,
        reverse=bool(reverse),
        initial=nodes[0].tolist(),
        goal=nodes[-1].tolist(),
        path=path.tolist(),
    )


def reset(env, task, row):
    settings = dict(
        state=np.array(row["initial"], np.float32), target_state=np.array(row["goal"], np.float32)
    )
    if task == "tworoom":
        axis = int(row["kind"].startswith("vertical"))
        env.variation_space.set_init_value(
            {"wall.axis": axis, "door.position": np.array([row["door"], 49, 49], dtype=np.int64)}
        )
    env.reset(seed=int(row["seed"]), options=settings)
    if task == "fourroom":
        env._set_closed_door_idx(row["door"])
        check(env.closed_door == row["kind"], "Closed door")
    else:
        check(env.wall_axis == axis and env.door_positions.tolist() == [row["door"]], "Door")
    check(
        env.agent_position.tolist() == row["initial"]
        and env.target_position.tolist() == row["goal"],
        "Endpoint reset",
    )


def witness(env, task, row):
    reset(env, task, row)
    current = env.render().copy()
    reached = 0
    for k, u in enumerate(row["path"], 1):
        _, _, hit, stop, _ = env.step(np.asarray(u, dtype=np.float64))
        check(not stop, "Witness truncated")
        if hit and reached == 0:
            reached = k
    end = env.render().copy()
    check(0 < reached <= len(row["path"]) <= BUDGET[task] and hit, "Route infeasible")
    check(
        np.linalg.norm(np.asarray(row["goal"]) - env.agent_position.numpy()) < 0.01,
        "Unexpected collision or final position",
    )
    return reached, np.stack((current, end))


def location(task):
    return HOME / f"{task}.jsonl"


def read_cases(task):
    dataset = [json.loads(line) for line in location(task).read_text().splitlines()]
    check(len(dataset) == PER * len(GROUPS[task]), "Panel size")
    seen = set()
    for j in range(4):
        rng = np.random.default_rng([SEEDS[task], j])
        for i in range(PER):
            r = dataset[j * PER + i]
            ref = route(task, rng, j, i % 2)
            check(all(r[k] == v for k, v in ref.items()), "Wrong route")
            check(0 < r["reached"] <= len(r["path"]) <= BUDGET[task], "Witness")
            check(np.abs(r["path"]).max() <= 1, "Action limits")
            check(len(r["frames"]) == 2 and r["frames"][0] != r["frames"][1], "Endpoints")
            key = tuple(r["frames"])
            check(key not in seen and all(len(h) == 64 for h in key), "Image identity")
            seen.add(key)
    return dataset


def run(task, pilot, write, offline):
    if offline:
        check(not pilot and not write, "Need simulation")
        print(task, len(read_cases(task)))
        return
    from fiber.evaluate import close_env, make_env

    from .transfer import setup

    if task == "fourroom":
        from fiber.hbench import make as make_env
    setup()
    env = make_env(task)
    HOME.mkdir(exist_ok=True, parents=True)
    n = 2 if pilot else PER
    records = []
    frames = []
    try:
        for j, group in enumerate(GROUPS[task]):
            rng = np.random.default_rng([SEEDS[task] + int(pilot), j])
            for i in range(n):
                r = route(task, rng, j, i % 2)
                first, pair = witness(env, task, r)
                other, repeat = witness(env, task, r)
                check(first == other and np.array_equal(pair, repeat), "Unstable episode")
                r.update(reached=first, frames=[sha(f.tobytes()) for f in pair])
                records.append(r)
                frames.append(pair)
            print(group, n, "verified twice", flush=True)
    finally:
        close_env(env)
    if not pilot:
        text = "".join(
            json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in records
        )
        emit(location(task), text, write)
        store(task, {"rgb": np.stack(frames)})
        read_cases(task)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=tuple(SEEDS))
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--offline", action="store_true")
    run(**vars(cli.parse_args()))
