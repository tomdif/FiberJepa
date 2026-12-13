"""Evaluate two pinned releases on identical, reachable PushT image pairs.

The solver runs its own task loop. Record the exact commands at the unwrapped
simulator and the command numbers at which the solver was consulted. No
commands, intermediate frames or actions from a witness enter the task file.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from .transcript import ROOT, check, emit, read, sha
from .turn_return import BUDGET, CACHE, GOAL, Arcs

PEERS = ("hjepa_l2", "lewm")
SEEDS = (42, 43, 44)
SOURCE = "3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7"
OUT = ROOT / "turn-reference"
PER_GROUP = 64


def selected(pilot):
    if pilot:
        return [0, 192]
    return [256 * i + j for j in range(PER_GROUP) for i in range(4)]


def endpoints(db, ids):
    records = []
    for i in ids:
        c = db.source[i]
        state = torch.tensor([c["initial"], c["goal"]], dtype=torch.float64)
        records.append(
            dict(
                action=torch.zeros(2, 2),
                episode_idx=torch.tensor([i, i]),
                pixels=torch.from_numpy(db.frames_rgb[i]).permute(0, 3, 1, 2).contiguous(),
                proprio=state[:, [0, 1, 5, 6]].float(),
                state=state,
                step_idx=torch.tensor([0, GOAL]),
                seed=torch.tensor([c["seed"]] * 2),
            )
        )
    return dict(
        data=records,
        columns=list(records[0]),
        episodes_idx=ids,
        start_steps=[0] * len(ids),
        goal_offset_steps=GOAL,
        eval_budget=BUDGET,
        process={},
    )


def put(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        check(read(path) == obj, "Changed evidence")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
        tmp.replace(path)


@contextmanager
def tape(dest, db, ids):
    from stable_worldmodel.envs.pusht.env import PushT
    from stable_worldmodel.policy import WorldModelPolicy

    reset = PushT.reset
    step = PushT.step

    starts_by_seed = {db.source[i]["seed"]: np.asarray(db.source[i]["initial"]) for i in ids}
    check(len(starts_by_seed) == len(ids), "Duplicate reset seeds")

    def seed_as_int(self, *, seed=None, options=None):
        # World materializes dataset seeds as NumPy scalars, Gym requires Python int.
        # A random pose followed by _set_state can keep contact impulses.
        # Supply the exact stationary start to reset, as for the witness.
        if seed in starts_by_seed:
            s = starts_by_seed[seed]
            options = dict(options or {}, state=s.copy(), goal_state=s.copy())
        return reset(self, seed=None if seed is None else int(seed), options=options)

    get = WorldModelPolicy.get_action
    pending = iter(
        (j, i)
        for j, i in enumerate(ids)
        if not (dest / "chunks" / f"tasks_{j:03d}-{j + 1:03d}.json").exists()
    )
    actions = []
    starts = []
    term = []
    dtype = None

    def poll(self, info_dict, **kwargs):
        if not self._action_buffer:
            starts.append(len(actions))
        return get(self, info_dict, **kwargs)

    def log(self, action):
        nonlocal dtype
        if not actions:
            j, i = next(pending)
            expected = db.source[i]
            check(
                np.allclose(self._get_obs(), expected["initial"], rtol=0, atol=1e-8),
                "Different start",
            )
            check(np.array_equal(self.goal_state, expected["goal"]), "Different target")
            check(np.array_equal(self.render(), db.frames_rgb[i, 0]), "Different RGB")
            dtype = action.dtype.str
            self_index[:] = [j, i]
        check(
            action.shape == (2,) and action.dtype.str == dtype and np.isfinite(action).all(),
            "Command",
        )
        actions.append(action.copy())
        ret = step(self, action)
        check(not ret[3], "Early truncation")
        if ret[2]:
            term.append(len(actions))
        if len(actions) == BUDGET:
            j, i = self_index
            data = np.stack(actions)
            put(
                dest / "tapes" / f"{j:03d}.json",
                dict(
                    index=i,
                    dtype=dtype,
                    actions=data.tolist(),
                    digest=sha(data.tobytes()),
                    calls=starts.copy(),
                    hits=term.copy(),
                ),
            )
            actions.clear()
            starts.clear()
            term.clear()
        return ret

    self_index = []
    PushT.reset = seed_as_int
    PushT.step = log
    WorldModelPolicy.get_action = poll
    try:
        yield
        check(not actions and next(pending, None) is None, "Interrupted action trace")
    finally:
        WorldModelPolicy.get_action = get
        PushT.step = step
        PushT.reset = reset


def replay(db, rows):
    from fiber.evaluate import close_env, make_env

    env = make_env("pusht")
    try:
        for r in rows:
            i = r["index"]
            db.configure(env, i * (GOAL + 1), GOAL, 0)
            u = np.asarray(r["actions"], dtype=r["dtype"])
            check(
                sha(u.tobytes()) == r["digest"] and u.shape == (BUDGET, 2), "Invalid command trace"
            )
            hit = []
            for t, a in enumerate(u, 1):
                _, _, ok, stop, _ = env.step(a)
                check(not stop, "Truncated")
                if ok:
                    hit.append(t)
            check(hit == r["hits"], f"Replay on task {i}")
    finally:
        close_env(env)


def collect(dest, db, ids):
    import yaml

    metrics = yaml.safe_load((dest / "metrics.yaml").read_text())
    check(metrics["chunk_size"] == 1 and len(metrics["episode_successes"]) == len(ids), "Grid")
    rows = []
    for j, i in enumerate(ids):
        path = dest / "chunks" / f"tasks_{j:03d}-{j + 1:03d}.json"
        chunk = read(path)
        rec = read(dest / "tapes" / f"{j:03d}.json")
        check(rec["index"] == i and chunk["seeds"] == [db.source[i]["seed"]], "Identity")
        first = next(iter(rec["hits"]), 0)
        check(chunk["loaded_eval_original_lengths"] == [2] and chunk["solve_records"], "Calls")
        check(
            bool(first) == chunk["episode_successes"][0] == metrics["episode_successes"][j],
            "Outcome",
        )
        for t in [chunk["steps_to_success"][0], metrics["steps_to_success"][j]]:
            check(t == first if first else math.isnan(t), "First success")
        rows.append(
            dict(
                **rec,
                first=first,
                solves=chunk["solve_records"],
                seconds=chunk["evaluation_time"],
                chunk=sha(path.read_bytes()),
            )
        )
    replay(db, rows)
    return rows


def run(family, seed, pilot):
    from scripts.reference_h import INFO, OmegaConf, fetch, planning_eval, repo, reviewed

    key = "practice"
    if not pilot:
        from .turn_lock import lock

        _, key = lock()
    panel = "practice" if pilot else "independent"
    db = Arcs(panel)
    ids = selected(pilot)
    name = "pusht_" + family
    prefix = f"pusht/{name}/seed{seed}/"
    weight = prefix + name + "_object.ckpt"
    normal = prefix + "normalizer.pt"
    file = fetch(weight)
    fetch(normal)
    code = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    check(
        code == SOURCE
        and (repo / "stable_worldmodel").resolve()
        == Path(planning_eval.swm.__file__).resolve().parent,
        "Evaluator",
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "h_jepa",
            "stable_worldmodel",
        ],
        check=True,
    )
    kind = "flat" if family == "lewm" else "l2"
    config = repo / f"h_jepa/config/eval/pusht_{kind}.yaml"
    cfg = OmegaConf.load(config)
    check(cfg.eval.eval_budget == BUDGET and cfg.eval.goal_offset_steps == GOAL, "Times")
    cfg.seed = seed
    cfg.eval.num_eval = len(ids)
    check(
        [v.method for v in cfg.eval.callables] == ["_set_state", "_set_goal_state"], "Reset order"
    )
    # reset already installs the start. Keep the upstream goal setter.
    cfg.eval.callables = [cfg.eval.callables[1]]
    cfg.policy = str(file.resolve())
    dest = CACHE / panel / f"{family}_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    cfg.output.dir = str(dest.resolve())
    tensor = dest / "endpoints.pt"
    torch.save(endpoints(db, ids), tensor)
    cfg.load_eval_trajs_path = str(tensor.resolve())
    with torch.serialization.safe_globals(reviewed()):
        obj = torch.load(file, map_location="cpu", weights_only=True)
        receipt = dict(
            panel=panel,
            model=family,
            lock=key,
            source=db.digest,
            seed=seed,
            revision=INFO["revision"],
            code=code,
            parameters=sum(p.numel() for p in obj.parameters()),
            checkpoint=INFO["files"][weight],
            normalizer=INFO["files"][normal],
            config=sha(config.read_bytes()),
            torch=str(torch.__version__),
            generator=sha(Path(__file__).read_bytes()),
            indices=ids,
        )
        stamp = dest / "run.json"
        emit(stamp, receipt, not stamp.exists())
        with tape(dest, db, ids):
            planning_eval.run_planning_eval(cfg, model=obj.cuda(), results_dir=dest)
    rows = collect(dest, db, ids)
    put((dest if pilot else OUT) / f"{family}_{seed}.json", dict(config=receipt, rows=rows))
    print("Replayed", panel, family, seed, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=PEERS)
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
