"""Collect the same training starts with empirical action trajectories.

Replace only the future actions of the deliberately excited four-way sets.
Use four distinct training episodes already in the locked replay per group.
Keep the original seed, starting images, prefix and active controls.
"""

import argparse
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import omni_v12_branch_fit as base
from . import omni_v12_sibling as s
from . import omni_v12_sibling_data as data
from .omni_v12_cache import file_digest, save_json

ROOT = s.OUT.parent / "replayed_paths"
CACHE = Path("scratch/v12_replayed_paths")
ACTIONS = Path("scratch/v12_replayed_commands")
read = s.read
OFFSET = 905731
FOLD = "train"
WORKERS = 8


def source(name):
    meta = base.BASE / (name + ".json")
    record = read(meta)
    src = base.REPLAY / base.registry.CACHE / (name + ".npz")
    assert record["name"] == name and file_digest(src) == record["sha"]
    assert record["plan"] == base.PARENT == file_digest(base.BASE / "plan.json")
    with np.load(src, allow_pickle=False) as z:
        episodes = z["episode"]
        assert episodes.tolist() == read(base.BASE / "plan.json")["registry"][name]["ids"]
        assert len(set(episodes.tolist())) == len(episodes) == record["n"]
        u = z["commands"]
    assert u.shape == (len(episodes), 10, 4, record["axes"]) and np.isfinite(u).all()
    assert int((np.abs(u) > 1).sum()) == record["outside"]
    return u.clip(-1.0, 1.0).astype(np.float32), episodes


def draw(seed, bank):
    rng = np.random.default_rng([OFFSET, seed])
    idx = rng.choice(len(bank), size=4, replace=False)
    t = rng.integers(0, 5, size=4)
    u = np.zeros((4, 6, 4, 8), np.float32)
    u[:, :, :, : bank.shape[-1]] = bank[idx[:, None], t[:, None] + np.arange(6)]
    return idx, t, u


def tape(name, i, d, bank):
    seed, pre, _ = s.tape(name, FOLD, i, d)
    idx, t, u = draw(seed, bank)
    return seed, pre, u, idx, t


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=range(WORKERS), required=True, type=int)
    w = p.parse_args().worker
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    book = read(data.PLAN)
    assert book["code"] == file_digest(Path(data.__file__)) and read(s.OUT / "plan_0.json")[
        "code"
    ] == file_digest(Path(s.__file__))
    for k in (ROOT, CACHE, ACTIONS):
        k.mkdir(exist_ok=True, parents=True)
    plan = ROOT / f"plan_{w}.json"
    meta = dict(
        code=file_digest(Path(__file__)),
        collector=file_digest(Path(s.__file__)),
        loader=file_digest(Path(base.__file__)),
        base=base.PARENT,
        original=file_digest(data.PLAN),
        offset=OFFSET,
        split=FOLD,
        workers=WORKERS,
        domains=s.TASKS,
        sim=file_digest(Path(s.evaluate.__file__)),
        inputs={t: file_digest(base.BASE / (t + ".json")) for t in s.TASKS},
        criterion="Only the unique eligible training starts. Preserve the exact prefix and original branch observations. Draw four distinct episode indices without replacement from each existing training bank, and one uniform six-block window per episode. No actions from evaluation logs. Exclude complete groups only on termination or failed identity check. Save all counts. No policy or optimizer gets source names or episode identifiers.",
    )
    if plan.exists():
        assert read(plan) == meta
    else:
        save_json(plan, meta)
    lock = file_digest(plan)
    print("sealed", w, lock, flush=True)
    for name in s.TASKS:
        bank, episodes = source(name)
        action = s.sha(bank)
        if w == 0:
            target = ACTIONS / (name + ".npz")
            if target.exists():
                with np.load(target) as old:
                    assert np.array_equal(old["commands"], bank) and np.array_equal(old["episode"], episodes)
            else:
                tmp = target.with_suffix(".part.npz")
                np.savez_compressed(tmp, commands=bank, episode=episodes)
                tmp.rename(target)
        env = s.evaluate.make_env(name)
        tic = time.monotonic()
        try:
            d = env.action_space.shape[0]
            assert d == bank.shape[-1]
            for lo in range(w * 16, 1024, WORKERS * 16):
                key = f"{name}_train_{lo:04}"
                src = s.OUT / (key + ".json")
                assert file_digest(src) == book["parts"][src.name]
                path = ROOT / (key + ".json")
                dst = CACHE / (key + ".npz")
                if path.exists():
                    q = read(path)
                    assert q["plan"] == lock and q["sha"] == file_digest(dst)
                    continue
                assert not dst.exists()
                events = []
                kept = []
                for r in read(src)["rows"]:
                    i = r["i"]
                    if i not in book["ids"][FOLD][name]:
                        continue
                    seed, pre, u, idx, t = tape(name, i, d, bank)
                    assert r["seed"] == seed and len(pre) == r["history"]
                    with patch.object(s, "tape", return_value=(seed, pre, u)):
                        event, row = s.collect(env, name, FOLD, i)
                    event.update(indices=idx.tolist(), offsets=t.tolist())
                    if row is not None:
                        if not all(event[k] == r[k] for k in ("current", "context")):
                            event["reject"] = "initial image mismatch"
                        else:
                            kept.append(row)
                    events.append(event)
                pack = {k: np.stack([item[k] for item in kept]) for k in kept[0]} if kept else {}
                tmp = dst.with_suffix(".part.npz")
                np.savez_compressed(tmp, **pack)
                tmp.rename(dst)
                save_json(
                    path,
                    dict(
                        plan=lock,
                        original=file_digest(src),
                        commands=action,
                        domain=name,
                        lo=lo,
                        rows=events,
                        sha=file_digest(dst),
                        size=dst.stat().st_size,
                    ),
                )
                print(w, key, len(kept), len(events), round(time.monotonic() - tic, 1), flush=True)
        finally:
            s.evaluate.close_env(env)


if __name__ == "__main__":
    run()
