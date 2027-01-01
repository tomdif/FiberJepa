"""Validate the paired interventions and lock a common sample before fitting."""

from pathlib import Path

import numpy as np
import torch

from . import omni_v12_replayed_paths as source
from .omni_v12_cache import file_digest, save_json

original = source.data
s = source.s
read = s.read
OUT = source.ROOT.parent / "empirical_data"
PLAN = OUT / "plan.json"


def paired(name, lo, book, lock, bank):
    label, digest, rows, old = original.check(name, "train", lo, book["plan"])
    assert book["parts"][label] == digest
    p = source.ROOT / label
    d = read(p)
    assert (
        d["plan"] == lock
        and d["original"] == digest
        and d["domain"] == name
        and d["lo"] == lo
        and d["commands"] == s.sha(bank)
    )
    assert [r["i"] for r in d["rows"]] == [r["i"] for r in rows if r["i"] in book["ids"]["train"][name]]
    path = source.CACHE / (p.stem + ".npz")
    assert file_digest(path) == d["sha"] and path.stat().st_size == d["size"]
    with np.load(path) as a:
        new = {k: a[k] for k in a.files}
    index = []
    j = 0
    for r in d["rows"]:
        i = r["i"]
        before = rows[i - lo]
        assert all(r[k] == before[k] for k in ("i", "seed", "axes", "history"))
        seed, pre, u, idx, t = source.tape(name, i, r["axes"], bank)
        assert seed == r["seed"] and idx.tolist() == r["indices"] and t.tolist() == r["offsets"]
        assert r["tape"] == s.sha(np.concatenate([pre, u.reshape(-1, 4, 8)]))
        if "reject" in r:
            assert r["reject"] in ("render", "terminated", "initial image mismatch")
            continue
        assert (
            r["resets"] == 4
            and r["steps"] == 4 * (24 + 4 * len(pre))
            and r["delta"] <= 1
            and r["mean"] < 0.01
        )
        assert (
            r["context"] == s.sha(new["context"][j]) == before["context"]
            and r["current"] == before["current"]
        )
        assert r["goals"] == s.sha(new["goals"][j]) and r["endpoints"] == [
            s.sha(x[-1]) for x in new["goals"][j]
        ]
        assert np.array_equal(new["commands"][j], u) and new["index"][j] == i
        index.append(old["index"].tolist().index(i))
        j += 1
    assert all(len(v) == j for v in new.values())
    if j:
        for k in ("index", "axes", "visible", "context", "previous"):
            assert np.array_equal(new[k], old[k][index])
        for k in ("goals", "commands"):
            new["excited_" + k] = old[k][index]
    return label, file_digest(p), new


def scan(device=None):
    book = read(original.PLAN)
    assert file_digest(Path(original.__file__)) == book["code"]
    first = source.ROOT / "plan_0.json"
    lock = file_digest(first)
    assert all(file_digest(source.ROOT / f"plan_{w}.json") == lock for w in range(source.WORKERS))
    spec = read(first)
    assert spec["code"] == file_digest(Path(source.__file__)) and spec["original"] == file_digest(
        original.PLAN
    )
    assert spec["collector"] == file_digest(Path(s.__file__)) and spec["sim"] == file_digest(
        Path(s.evaluate.__file__)
    )
    assert spec["split"] == "train" and spec["domains"] == s.TASKS and spec["base"] == source.base.PARENT
    parts = {}
    batches = []
    ids = {}
    for name in s.TASKS:
        ids[name] = []
        bank, _ = source.source(name)
        for lo in range(0, 1024, 16):
            label, h, b = paired(name, lo, book, lock, bank)
            parts[label] = h
            if b:
                ids[name].extend(b["index"].tolist())
                if device is not None:
                    batches.append(b)
    manifest = dict(
        code=file_digest(Path(__file__)),
        plan=lock,
        ids=ids,
        parts=parts,
        criterion="Restrict both arms to the same retained current images, previous observations, executed prefixes, training starts and action masks in the same order. Neither endpoint movement nor goal agreement selects a set. Training only.",
    )
    counts = [len(v) for v in ids.values()]
    if PLAN.exists():
        assert read(PLAN) == manifest
    else:
        assert device is None
        OUT.mkdir(exist_ok=True, parents=True)
        save_json(PLAN, manifest)
    print("sealed", file_digest(PLAN), counts, flush=True)
    if device is not None:
        return {
            k: torch.from_numpy(np.concatenate([b[k] for b in batches])).to(device) for k in batches[0]
        }, counts


def select(data, mode):
    assert mode in ("empirical", "excited", "mixed")
    bank = {k: v for k, v in data.items() if not k.startswith("excited_")}
    for k in ("goals", "commands"):
        x = data["excited_" + k]
        u = data[k]
        if mode == "excited":
            bank[k] = x
        if mode == "mixed":
            # Alternate pair types by index. The synthetic pair is
            # antipodal in either case. Always keep both partners.
            choice = (data["index"] % 2) * 2
            pick = torch.stack([choice, choice + 1], dim=1)
            idx = torch.arange(len(x), device=x.device)[:, None]
            bank[k] = torch.cat((u[:, :2], x[idx, pick]), 1)
    return bank


if __name__ == "__main__":
    scan()
