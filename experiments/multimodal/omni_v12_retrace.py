"""Measure which visual changes persist after a zero-sum command sequence.

Execute identical eight-command prefixes followed by either rest or
negating the commands in reverse time. Include both polarities and a
neutral baseline. Any mismatch in common prefix images rejects the set.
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

ROOT = s.OUT.parent / "retrace"
CACHE = Path("scratch/v12_retrace")
ACTIONS = Path("scratch/v12_replayed_commands")
read = s.read
OFFSET = 2895691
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
    idx = rng.integers(0, len(bank), size=1)
    t = rng.integers(0, 9, size=1)
    path = bank[idx[0], t[0] : t[0] + 2].reshape(8, -1)
    return idx, t, design(path)


def design(path):
    assert (
        path.ndim == 2
        and path.shape[0] == 8
        and 1 <= path.shape[1] <= 8
        and np.isfinite(path).all()
        and np.abs(path).max() <= 1.0
    )
    u = np.zeros((5, 24, 8), np.float32)
    d = path.shape[1]
    u[1:3, :8, :d] = path
    u[2, 8:16, :d] = -path[::-1]
    u[3:5] = -u[1:3]
    return u.reshape(5, 6, 4, 8)


def paired(goals):
    assert goals.shape == (5, 6, 112, 112, 3) and goals.dtype == np.uint8
    return bool(np.array_equal(goals[[1, 3], :2], goals[[2, 4], :2]))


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
        criterion="All accepted training contexts, same prefix. Rate changes in final image against a matched all-zero path, with eight commands from the training bank followed by sixteen zeros, or by a negated time reversal then eight zeros. Repeat for both signs. Exclude whole sets for early termination or image drift, compare exact shared outbound images. Primary diagnostic is paired mean squared image error versus all-zero at 24, averaged over signs. A secondary diagnostic measures local reduction on a 16 by 16 grid. Do not infer identity or contact from reversal alone. Training subset index below 768, diagnostic subset 768 and up. No evaluation episode in either. All controls must be shared.",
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
                            if paired(row["goals"]):
                                kept.append(row)
                            else:
                                event["reject"] = "outbound mismatch"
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
