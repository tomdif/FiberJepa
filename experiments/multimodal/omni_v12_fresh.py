"""Freeze unpublished pairings before any search. Reconstruct the released
world-training split from episode IDs and check it against the parent
checkpoint. No actions, returns, rewards or semantic annotations are packed.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from fiber import data

from . import omni_v12_foundation_eval as base
from . import omni_v12_foundation_pack as pack
from . import robot_data
from .omni_v12_cache import file_digest, save_json

FRESH = Path("results/multimodal/omni_v12/fresh")
ARCHIVE = Path("scratch/v12_unseen")
WORLD = Path("models/multimodal/fiber_v5_world_s2.pt")
SOURCE = Path("models/multimodal/fiber_v6_omni.pt")
SEED = 882614227
N = 192


def read(f):
    return json.loads(f.read_text())


def digest(v):
    return hashlib.sha256(np.array(v, dtype="<i4").tobytes()).hexdigest()


def draw(t, ep, n, seed):
    groups = robot_data.groups(ep, t)
    old = read(pack.REG)[t]
    registry = set(old["joint"]["episode"] + old["confirm"]["episode"])
    public = set(np.flatnonzero(ep.ban).tolist())
    hold = set(np.r_[ep.val, ep.test, ep.audit, ep.extra, ep.reserve, ep.study].tolist())
    known = registry | public | hold | set(groups["dev"]) | set(groups["test"])
    train = sorted(i for i, count in enumerate(ep.lengths) if count >= 38 and i not in known)
    root = FRESH.parent
    index = read(root / t / "index.json")["splits"]
    panels = read(root / "pfi" / t / "panels.json")
    block = dict(
        registered=registry,
        public=public,
        v5=set(train),
        robot=set(np.concatenate(list(groups.values())).tolist()),
        v10=set(read(pack.SPLIT)[t]["train_episodes"]),
        pilot=set(index["train"] + index["dev"] + index["confirm"]),
        pfi=set(panels["train"] + panels["excluded"]),
    )
    free = sorted(i for i in hold.difference(*block.values()) if ep.lengths[i] > 25)
    rng = np.random.default_rng(seed)
    assert len(free) >= n, (t, len(free))
    chosen = rng.permutation(free)[:n]
    assert all(set(chosen).isdisjoint(v) for v in block.values())
    r = ep.offsets[chosen] + rng.integers(0, ep.lengths[chosen] - 25)
    assert np.array_equal(ep.ep[r], chosen) and np.array_equal(ep.ep[r + 25], chosen)
    return r, dict(
        allowed=free,
        training=train,
        rejected={k: len(v) for k, v in block.items()},
        overlaps={k: len(set(chosen) & v) for k, v in block.items()},
    )


def run():
    assert file_digest(SOURCE) == base.WEIGHT
    model = torch.load(SOURCE, map_location="meta", weights_only=True, mmap=True)
    parent = file_digest(WORLD)
    assert model["meta"]["world_source_sha256"] == parent
    source = torch.load(WORLD, map_location="meta", weights_only=True, mmap=True)["meta"]
    FRESH.mkdir(exist_ok=True, parents=True)
    ARCHIVE.mkdir(exist_ok=True, parents=True)
    for ti, t in enumerate(base.TASKS):
        with data.Archive(t, root="/root/jepa-lab/data") as db:
            ep = db.episodes
            rows, plan = draw(t, ep, N, SEED + ti)
            assert digest(plan["training"]) == source["clean_full_train_sha"][t]
            both = np.r_[rows, rows + 25]
            order = both.argsort()
            assert len(set(both)) == 2 * N
            vals = {k: db._f[k][both[order]][np.argsort(order)] for k in pack.FIELDS[t]}
            y = db.frames(both)
            assert y.shape == (2 * N, 224, 224, 3)
            dst = ARCHIVE / f"{t}.npz"
            fields = dict(
                row=rows, episode=ep.ep[rows], start=ep.st[rows], rgb=y, axes=db.act.shape[-1], **vals
            )
            if not dst.exists():
                f = dst.with_suffix(".part.npz")
                np.savez_compressed(f, **fields)
                f.rename(dst)
            with np.load(dst) as d:
                assert set(d.files) == set(fields) and all(np.array_equal(v, d[k]) for k, v in fields.items())
            x = dict(
                task=t,
                n=N,
                seed=SEED + ti,
                draw=plan,
                sha=file_digest(dst),
                row=rows.tolist(),
                episode=ep.ep[rows].tolist(),
                start=ep.st[rows].tolist(),
                length=ep.lengths[ep.ep[rows]].tolist(),
                offset=ep.offsets[ep.ep[rows]].tolist(),
                model=base.WEIGHT,
                parent=parent,
                train_sha=source["clean_full_train_sha"][t],
                steps=source["world_v5_steps"],
                code=file_digest(Path(__file__)),
                archive=file_digest(Path(data.__file__)),
                registry=file_digest(pack.REG),
                split=file_digest(pack.SPLIT),
                old=file_digest(FRESH.parent / t / "index.json"),
                other=file_digest(FRESH.parent / "pfi" / t / "panels.json"),
                purpose="One start per episode. Offset 25. Cross goals rotate by 7 within blocks of 16. Rows 0 to 63 for screening. Reserve rows 64 to 191 for locked confirmation. Both standard and cross receive 50 commands and the same observation cadence of 4. No tuning on reserved rows.",
            )
            dest = FRESH / f"{t}.json"
            if dest.exists():
                assert x == read(dest)
            else:
                save_json(dest, x)
            print(t, len(plan["allowed"]), N, plan["overlaps"], dst.stat().st_size, flush=True)


if __name__ == "__main__":
    run()
