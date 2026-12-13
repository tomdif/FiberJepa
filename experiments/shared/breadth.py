"""Additional routes between opposite quadrants. No training on FourRoom."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from fiber import hbench as h
from fiber.evaluate import save_result, solve_batch
from fiber.mobility import Settings, policy

from .horizon import BATCH, SEED, Images, actor, pool, replay
from .transcript import FITS, ROOT, check, read, sha

DATA = Path("data/hjepa/fourroom_tp35_d1.h5")
DRAW = 217865078
OFFSET = 75
DEV = 64
TEST = 512
EXCLUDE = 950
MAPPING = {
    "guided": Settings(),
    "steady": Settings(memory=False),
    "straight": Settings(straight=True),
    "slower": Settings(speed=0.60),
    "quick": Settings(speed=1.0),
    "narrow": Settings(margin=0.85),
    "wide": Settings(margin=2.2),
}


def sample(state):
    """Choose one eligible goal per episode, then split without reuse."""
    check(state.shape == (3750, 401, 2), "Source shape")
    opposite = ((state[:, :-OFFSET] > 112) != (state[:, OFFSET:] > 112)).all(axis=2)
    pool = np.flatnonzero(opposite.any(axis=1))
    rng = np.random.default_rng(DRAW)
    eps = rng.permutation(pool[pool >= EXCLUDE])[: DEV + TEST]
    starts = np.asarray([rng.choice(np.flatnonzero(opposite[e])) for e in eps])
    check(len(np.unique(eps)) == TEST + DEV, "Need distinct episodes")
    return np.stack((eps, starts), 1).astype(int)


class Archive(Images):
    def __init__(self, dev=True, source=DATA):
        import h5py
        import hdf5plugin  # noqa: F401

        self.task = "fourroom"
        self.offset = OFFSET
        self.width = 2
        self.act = np.empty((0, self.width), np.float32)
        self.cases = []
        with h5py.File(source, "r") as file:
            check((file["ep_len"][:] == 401).all(), "Unexpected archive")
            both = sample(file["state"][:].reshape(-1, 401, 2))
            pairs = both[:DEV] if dev else both[DEV:]
            self.digest = sha(both.astype("<i8").tobytes())
            for ep, start in pairs:
                row = int(ep * 401 + start)
                case = {
                    k: np.stack([file[k][row], file[k][row + OFFSET]])
                    for k in ("state", "pixels", "distractor_xy", "closed_door_idx")
                }
                # The authors' release pads absent actors with NaN up to five slots.
                check(case["distractor_xy"].shape == (2, 1, 2), "One distractor required")
                case["distractor_xy"] = np.pad(
                    case["distractor_xy"], ((0, 0), (0, 4), (0, 0)), constant_values=np.nan
                ).astype(np.float64)
                check(case["pixels"].shape == (2, 224, 224, 3), "Image format")
                check(np.equal(*case["closed_door_idx"]).all(), "Door changes")
                self.cases.append(dict(case, episode=int(ep), start=int(start), length=OFFSET + 1))
            self.rows = (OFFSET + 1) * np.arange(len(pairs))
            self.episodes = SimpleNamespace(
                ep=np.repeat(pairs[:, 0], OFFSET + 1),
                st=np.repeat(pairs[:, 1], OFFSET + 1),
            )


def agent(name, seed, device):
    if name in ("shared", "paths"):
        return actor(name, seed, device)
    if name == "unmapped":
        from fiber.receding import build

        return build(Path(f"models/shared/tracker_shared_full_{seed}_local.pt"), device, "medium")
    return policy(
        Path(f"models/shared/mobility_{seed}.pt"), device, "medium", replace(MAPPING[name])
    )


def run_one(db, seed, name, device, agent_factory=agent):
    who = agent_factory(name, seed, device)
    where = ROOT / "breadth" / "development" / str(seed) / (name + ".json")
    cfg = dict(
        task=db.task,
        source=db.digest,
        offset=db.offset,
        batch=BATCH,
        seed=SEED,
        commit=5,
        history=False,
        variant=name,
        policy=who.meta,
        budget=h.BUDGET[db.task],
    )
    if not where.exists():
        records = []
        with pool(db.task) as envs:
            for i in range(0, len(db.rows), BATCH):
                r, _ = solve_batch(
                    who,
                    db,
                    db.rows[i : i + BATCH],
                    SEED + i,
                    d=db.offset,
                    budget=h.BUDGET[db.task],
                    commit=5,
                    history=False,
                    save_actions=True,
                    pool=envs,
                )
                records.extend(r)
        save_result(where, dict(config=cfg, records=records))
    result = read(where)
    check(result["config"] == cfg, "Stale result")
    replay(db, result["records"])
    f = np.array([r["first_hit"] for r in result["records"]])
    print(
        name,
        seed,
        "replayed",
        len(f),
        "solves",
        [int(((f > 0) & (f <= k)).sum()) for k in (75, 105, 150, 210)],
        "cost",
        round(np.where(f, f, h.BUDGET[db.task]).mean(), 2),
        flush=True,
    )


@torch.inference_mode()
def main(seed, names, device):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    db = Archive()
    print(db.digest, "loaded", len(db.cases), flush=True)
    for name in names:
        run_one(db, seed, name, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+")
    p.add_argument("--seed", type=int, choices=FITS, default=0)
    p.add_argument("--device", default="cuda")
    main(**vars(p.parse_args()))
