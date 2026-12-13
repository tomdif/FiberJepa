"""Cache initializations locally to repeat development runs without copying archives.

Only the evaluator can access the state arrays used at reset. No original dataset
images or states are included with the release. Use the same simulator package.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from fiber.evaluate import close_env, make_env, save_result, solve_batch

from .distance import LIMIT, OFFSET, SEED
from .transcript import FITS, ROOT, check, read, sha

BASE = Path("scratch/long-practice")
PANELS = ("distance", "extension", "geometry", "original")
STEP = 5
BATCH = 16


def extract(panel, folder):
    from fiber.data import Archive

    from . import distance
    from .balance import development
    from .practice import initialize

    initialize()
    if panel == "distance":
        context = Archive("pusht")
    else:
        context = development("pusht" if panel == "original" else panel)
    with context as source:
        if panel == "distance":
            db = source
            rows, _, groups = distance.panels(db)
            family = groups[db.episodes.ep[rows]]
        else:
            db, rows = source
            family = np.full(len(rows), -1)
        offset = OFFSET if panel == "distance" else 25
        ids = np.stack((rows, rows + offset), 1)
        both = db.frames(ids.ravel()).reshape(len(rows), 2, 224, 224, 3)
        if panel == "geometry":
            state = np.stack((db.initial, db.goal), axis=1)
        else:
            state = np.array([[db._f["state"][int(j)] for j in w] for w in ids])
        data = dict(
            row=rows,
            episode=db.episodes.ep[rows],
            start=db.episodes.st[rows],
            frames=both,
            state=state,
            family=family,
            **(dict(seeds=db.seeds) if panel == "geometry" else {}),
        )
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / (panel + ".npz")
        if not path.exists():
            with path.open("xb") as f:
                np.savez_compressed(f, **data)
        with np.load(path, allow_pickle=False) as f:
            check(all(np.array_equal(f[k], d) for k, d in data.items()), "Input drift")
        print(panel, len(rows), sha(path.read_bytes()), flush=True)


class Ends:
    task = "pusht"
    act = np.zeros((0, 2), np.float32)

    def __init__(self, panel, folder):
        self.panel = panel
        self.offset = OFFSET if panel == "distance" else 25
        self.budget = LIMIT if panel == "distance" else 50
        self.seed = SEED if panel == "distance" else 867254
        path = folder / (panel + ".npz")
        with np.load(path, allow_pickle=False) as f:
            self.ids = f["row"]
            self.family = f["family"]
            self.state = f["state"]
            self.ends = f["frames"]
            self.seeds = f["seeds"] if panel == "geometry" else None
            self.episodes = SimpleNamespace(
                ep=np.repeat(f["episode"], self.offset + 1),
                st=np.repeat(f["start"], self.offset + 1),
            )
        self.rows = np.arange(len(self.ids)) * (self.offset + 1)
        self.digest = sha(path.read_bytes())
        check(self.ends.shape == (len(self.rows), 2, 224, 224, 3), "Frame shapes")

    def frames(self, rows):
        i, t = np.divmod(rows, self.offset + 1)
        check(np.isin(t, [0, self.offset]).all(), "Only endpoint frames available")
        return self.ends[i, t // self.offset].copy()

    def configure(self, env, row, d, seed):
        i, r = divmod(row, self.offset + 1)
        check(r == 0 and d == self.offset, "Window")
        if self.seeds is not None:
            from .arrangements import reset

            reset(env, self.seeds[i], self.state[i, 0], self.state[i, 1])
            check(np.array_equal(self.ends[i, 0], env.render()), "Scene changed")
            return
        env.reset(seed=int(seed))
        env._set_state(self.state[i, 0].copy())
        env._set_goal_state(self.state[i, 1].copy())


@contextmanager
def simulators():
    group = []
    try:
        for _ in range(BATCH):
            group.append(make_env("pusht"))
        yield group
    finally:
        for env in group:
            close_env(env)


def replay(db, records):
    with simulators() as group:
        for i, (r, original) in enumerate(zip(records, db.ids, strict=True)):
            env = group[i % BATCH]
            db.configure(env, int(db.rows[i]), db.offset, db.seed + i)
            hit = r["first_hit"]
            actions = np.asarray(r["actions"], dtype="<f4")
            check(
                r["row"] == int(original) and 0 <= hit <= db.budget and r["success"] == bool(hit),
                "Start and hit",
            )
            check(
                actions.shape == (hit or db.budget, 2) and np.abs(actions).max() <= 1.000001,
                "Commands",
            )
            padded = np.pad(actions, ((0, db.budget - len(actions)), (0, 0)))
            check(sha(padded.tobytes()) == r["actions_sha256"], "Digest")
            for j, u in enumerate(actions, 1):
                _, _, done, truncated, _ = env.step(u.astype(np.float64))
                check(done == (j == hit) and not truncated, "Simulator replay")


def replay_long(folder):
    source = ROOT / "distance" / "development" / "0"
    db = Ends("distance", folder)
    for file in sorted(source.glob("*.json")):
        result = read(file)
        cfg = result["config"]
        check(
            cfg["offset"] == db.offset
            and cfg["budget"] == db.budget
            and cfg["seed"] == db.seed
            and not cfg["history"],
            "Mismatched inputs",
        )
        check(result["family"] == db.family.tolist(), "Group mismatch")
        replay(db, result["records"])
        print(file.name, "replayed", len(db.ids), flush=True)


def make(name, seed, device):
    from fiber import mobility
    from fiber.shared.policy import controller

    if name == "shared":
        return controller(Path(f"models/shared/tracker_shared_full_{seed}_local.pt"), device)
    if name == "unmapped":
        from fiber.receding import build

        return build(Path(f"models/shared/tracker_shared_full_{seed}_local.pt"), device, "medium")
    if name in ("medium", "continuous"):
        return mobility.policy(Path(f"models/shared/mobility_{seed}.pt"), device, name)
    from fiber import continuation, fused, learned_paths, retry, sweep

    if name in retry.TRIALS:
        return retry.build(Path(f"models/shared/prior_{seed}.pt"), device, name)

    if name in learned_paths.TRIALS:
        return learned_paths.build(Path(f"models/shared/prior_{seed}.pt"), device, name)

    if name in fused.TRIALS:
        return fused.build(Path(f"models/shared/mobility_{seed}.pt"), device, name)
    if name in continuation.TRIALS:
        return continuation.build(Path(f"models/shared/mobility_{seed}.pt"), device, name)

    return sweep.build(Path(f"models/shared/mobility_{seed}.pt"), device, name)


@torch.inference_mode()
def run(panel, folder, names, seed, device):
    import cv2

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    np.random.seed(42)
    db = Ends(panel, folder)
    from fiber import retry

    for name in names:
        actor = make(name, seed, device)
        cfg = dict(
            task="pusht",
            panel=panel,
            source=db.digest,
            batch=BATCH,
            seed=db.seed,
            offset=db.offset,
            budget=db.budget,
            history=False,
            variant=name,
            policy=actor.meta,
        )
        path = (
            ROOT
            / ("renew" if name in retry.TRIALS else "portable")
            / panel
            / str(seed)
            / (name + ".json")
        )
        if not path.exists():
            rec = []
            with simulators() as group:
                for i in range(0, len(db.rows), BATCH):
                    s, _ = solve_batch(
                        actor,
                        db,
                        db.rows[i : i + BATCH],
                        db.seed + i,
                        d=db.offset,
                        budget=db.budget,
                        commit=STEP,
                        history=False,
                        save_actions=True,
                        pool=group,
                    )
                    rec.extend(s)
            for r, v in zip(rec, db.ids, strict=True):
                r["row"] = int(v)
            save_result(path, dict(config=cfg, records=rec, family=db.family.tolist()))
        raw = read(path)
        check(raw["config"] == cfg, "Stale result")
        replay(db, raw["records"])
        f = np.array([r["first_hit"] for r in raw["records"]])
        print(
            panel,
            seed,
            name,
            "replayed",
            len(f),
            [int(((f > 0) & (f <= t)).sum()) for t in (25, 50, 75, 90)],
            round(float(np.where(f, f, db.budget).mean()), 3),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["export", "run", "replay-long"])
    p.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    p.add_argument("--names", nargs="+", default=["medium"])
    p.add_argument("--seed", choices=FITS, type=int, default=0)
    p.add_argument("--folder", type=Path, default=BASE)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.mode == "replay-long":
        replay_long(a.folder)
        raise SystemExit(0)
    for task in a.panels:
        if a.mode == "export":
            extract(task, a.folder)
        else:
            run(task, a.folder, a.names, a.seed, a.device)
