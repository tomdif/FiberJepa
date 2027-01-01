"""Apply the joint CLEAR and H-JEPA exclusions before any Cube updates."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_control as train_module
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read
from .omni_v12_hjepa_compare import DATA, OUT
from .omni_v12_hjepa_overlap import fingerprint

DST = ROOT / "hjepa_v2" / "clean_models"
ORIGINAL = ROOT / "cube" / "replication_v1"
INDEX = ROOT / "cube/index.json"
CACHE = Path("/dev/shm/omni_v12_cube")


class Subset:
    def __init__(self, table, ids):
        self.table = table
        self.ids = ids
        self.shape = (len(ids), *table.shape[1:])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, key):
        ep, t = key
        return self.table[self.ids[ep], t]


def clean():
    plan = read(OUT / "cube/plan.json")["protocol"]
    table = np.array(read(INDEX)["splits"]["train"])
    # Official scripts/data/split_cube.py uses the final 200 of 10000.
    keep = np.flatnonzero(table < 9800)
    assert np.all(table >= 0) and len(keep) == len(set(table[keep])) and len(keep) > 4000
    checks = read(OUT / "cube/overlap.json")
    assert checks["train_frames"] == 201 * len(table)
    assert checks["plan"] == file_digest(OUT / "cube/plan.json")
    assert not {k // 201 for k, i, j in checks["frame_matches"]}.intersection(keep)
    val = DATA / plan["data"]
    assert file_digest(val) == plan["hash"]
    q = torch.load(val, map_location="cpu", weights_only=True)
    # Independent check of the new replay, without consulting any scored action
    # to determine the training partition.
    windows = np.concatenate([fingerprint(r["action"].numpy()) for r in q["data"]])
    actions = np.load(CACHE / "actions.npy", mmap_mode="r")
    live = fingerprint(actions[keep].reshape(-1, 5))
    hits = np.isin(windows, np.unique(live))
    assert not hits.any()
    meta = dict(
        source=file_digest(Path(__file__)),
        data=file_digest(INDEX),
        audit=file_digest(OUT / "cube/overlap.json"),
        windows=len(windows),
        hits=int(hits.sum()),
        ids=table[keep].tolist(),
        removed=table[table >= 9800].tolist(),
        rule="Require original CLEAR-excluded train episode number < 9800",
    )
    lock = DST / "split.json"
    DST.mkdir(parents=True, exist_ok=True)
    if lock.exists():
        assert read(lock) == meta
    else:
        save_json(lock, meta)
    print("verified", len(keep), "episodes", len(windows), "windows", hits.sum(), "matches")
    return keep


def train():
    ids = clean()
    base_batch = train_module.batch

    def restricted(cache, *args, **kwargs):
        return base_batch(tuple(Subset(x, ids) for x in cache), *args, **kwargs)

    train_module.batch = restricted
    weights = {}
    try:
        for s in (3072, 3073, 3074):
            k = f"coherence_s{s}"
            cfg = read(ORIGINAL / k / "run.json")
            assert cfg.pop("source_sha256") == file_digest(Path(train_module.__file__))
            assert cfg.pop("index_sha256") == file_digest(INDEX)
            assert cfg.pop("parameters") == 3096406
            assert cfg.pop("visual_source_sha256") == file_digest(
                Path(__file__).with_name("omni_v12_coherence.py")
            )
            cfg.update(out=DST / k, cache=CACHE, index=INDEX, exclusion=file_digest(DST / "split.json"))
            if not (DST / k / "done.json").exists():
                train_module.train(argparse.Namespace(**cfg))
            assert read(DST / k / "run.json")["exclusion"] == cfg["exclusion"]
            assert (DST / k / "done.json").exists()
            weights[k] = file_digest(DST / k / "model_5000.pt")
            assert weights[k] != read(ORIGINAL / "weights.json")[k]
    finally:
        train_module.batch = base_batch
    save_json(DST / "weights.json", weights)


if __name__ == "__main__":
    train()
