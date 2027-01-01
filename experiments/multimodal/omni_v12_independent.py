"""Assemble unseen recordings and verify split membership and content.

First 384 episodes of the two expansion archives remain outside this
evaluation. The data reader may use metadata. Prediction never receives it.
"""

from pathlib import Path

import numpy as np

from . import omni_v12_advection_eval as prior
from .omni_v12_cache import file_digest

f = prior.f
held = prior.held
extra = prior.extra
ROOT = Path("scratch/v12_independent")
OUT = prior.OUT.parent / "independent"
CAMERA = [f"batch{j}_{view}" for j in range(2) for view in ["exterior", "wrist"]]
MAZE = ["fourroom", "ant"]
SEED = 6137977
N = 96


def path(t):
    if t in MAZE:
        return (
            ROOT / f"scratch/v12_expansion/{t}.npz",
            ROOT / f"results/multimodal/omni_v12/expansion/{t}.json",
        )
    if t in CAMERA:
        return (
            ROOT / f"scratch/v12_reserve_windows/{t}.npz",
            ROOT / f"results/multimodal/omni_v12/reserve_cameras/{t}.json",
        )
    return held.archive(t), None


def input_plan():
    old = f.read(held.OUT / "plan.json")["registry"]
    cameras = ROOT / "results/multimodal/omni_v12/reserve_cameras/plan.json"
    spec = f.read(cameras)
    excluded = {i for j in range(2) for i in old[f"batch{j}_exterior"]["ids"]}
    assert set(spec["excluded"]) == excluded and len(excluded) == 192
    records = {}
    for t in [*CAMERA, *MAZE, *held.EXTRA]:
        raw, metadata = path(t)
        digest = file_digest(raw)
        if t in CAMERA:
            reg = f.read(metadata)
            assert reg["plan"] == file_digest(cameras) and reg["sha"] == digest and reg["name"] == t
            assert set(reg["ids"]).isdisjoint(excluded)
            records[t] = dict(ids=reg["ids"], starts=reg["offsets"], meta=file_digest(metadata), input=digest)
        elif t in MAZE:
            reg = f.read(metadata)
            assert reg["training"] == 384 and reg["reserve"] == N and len(set(reg["ids"])) == 384 + N
            assert reg["sha"] == digest and reg["source"] != f.read(extra.manifest(t))["source"]
            records[t] = dict(
                ids=reg["ids"][384:], starts=reg["starts"][384:], meta=file_digest(metadata), input=digest
            )
        else:
            assert digest == old[t]["input"]
            with np.load(raw, allow_pickle=False) as content:
                ep = content["episode"]
                ids, first, counts = np.unique(ep, return_counts=True, return_index=True)
                assert counts.tolist() == old[t]["lengths"]
                pool = np.flatnonzero((counts >= 41) & ~np.isin(ids, old[t]["ids"]))
                rng = np.random.default_rng(SEED)
                use = np.sort(rng.choice(pool, N, replace=False))
                starts = [int(rng.integers(counts[i] - 40)) for i in use]
                records[t] = dict(
                    ids=ids[use].tolist(),
                    positions=use.tolist(),
                    rows=first[use].tolist(),
                    starts=starts,
                    input=digest,
                )
        assert len(set(records[t]["ids"])) == len(records[t]["starts"]) > 0
    assert records["libero_rgb"] == records["libero_wrist"]
    for j in range(2):
        a, b = [records[f"batch{j}_{name}"] for name in ["exterior", "wrist"]]
        assert a["ids"] == b["ids"] and a["starts"] == b["starts"]
    return records


def get_data(t, reg):
    if t in held.EXTRA:
        return held.get_data(t, reg)
    raw, _ = path(t)
    begin = 384 if t in MAZE else 0
    with np.load(raw, allow_pickle=False) as content:
        assert (
            content["episode"][begin:].tolist() == reg["ids"]
            and content["offset"][begin:].tolist() == reg["starts"]
        )
        return content["rgb"][begin:], content["commands"][begin:]
