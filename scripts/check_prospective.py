"""Paired outcomes by source episode, with deterministic action receipt checks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fiber.data import SEEDS, Episodes
from fiber.evaluate import save_result, sha
from fiber.push_panels import prospective


def sample():
    index = Path("data/pusht_state.npz")
    if index.is_file():
        with np.load(index) as archive:
            lengths = archive["ep_len"]
    else:
        import h5py

        with h5py.File("data/pusht_expert_train.h5", "r") as archive:
            lengths = archive["ep_len"][:]
    ep = Episodes(lengths, 550000, "pusht")
    rows = prospective(ep)
    assert len(rows) == len(np.unique(ep.ep[rows])) == 1607
    return [(int(r), int(ep.ep[r]), int(ep.st[r])) for r in rows]


def load(tag, seed, rows):
    path = Path("results/pusht") / f"{tag}_s{seed}_prospective_e42.json"
    d = json.loads(path.read_text())
    assert d["history"] and d["split"] == "prospective" and d["task"] == "pusht"
    assert d["offset"] == d["commit"] == 25 and d["batch"] == 40 and d["budget"] == 50
    assert d["n"] == len(rows) == len(d["outcomes"])
    p = d["policy"]
    assert (
        p["seed"] == seed and p["n"] == 256 and p["iters"] == 12 and p["rate"] == 1.0 and p["sweep"]
    )
    assert p["ckpt"] == sha(f"models/push_{seed}.pt") and p["flow_ckpt"] == sha(
        f"models/path_{seed}.pt"
    )
    assert p["edge_sha"] == sha("models/edge_prior.npz")
    if tag.startswith("covered"):
        name = "contact_control" if tag == "covered_control" else "contact"
        assert p["contact"] == sha(f"models/{name}_{seed}.pt")
        assert (
            p["parameters"] == 1869742 and p["direct"] and p["hidden"] is None and p["weight"] == 0
        )
    else:
        assert tag == "bridge" and p["parameters"] == 1767931
    hits = []
    for r, expected in zip(d["outcomes"], rows):
        assert (r["row"], r["episode"], r["start"]) == expected
        t = int(r["first_hit"])
        assert 0 <= t <= 50 and r["success"] == bool(t)
        a = np.zeros((50, 2), np.float32)
        v = np.asarray(r["actions"], dtype=np.float32)
        assert v.shape == (t or 50, 2) and np.isfinite(v).all() and np.abs(v).max() <= 1.001
        a[: len(v)] = v
        assert hashlib.sha256(a.tobytes()).hexdigest() == r["actions_sha256"]
        hits.append(t)
    assert np.count_nonzero(hits) == d["successes"]
    return hits


def compare(x, y):
    diff = (x.astype(float) - y).mean(0) * 100
    rng = np.random.default_rng(948351)
    res = np.concatenate(
        [diff[rng.integers(len(diff), size=(500, len(diff)))].mean(1) for _ in range(40)]
    )
    return dict(
        pp=float(diff.mean()),
        ci95=np.percentile(res, [2.5, 97.5]).tolist(),
        better_episodes=int((diff > 0).sum()),
        worse_episodes=int((diff < 0).sum()),
        net_votes=int(np.count_nonzero(x) - np.count_nonzero(y)),
    )


def report(tags):
    rows = sample()
    result = {}
    scores = {}
    for tag in tags:
        hits = np.array([load(tag, s, rows) for s in SEEDS])
        success = hits > 0
        first = success & (hits <= 25)
        scores[tag] = [success, first]
        result[tag] = dict(
            solved=int(success.sum()),
            per_seed=success.sum(1).tolist(),
            first=int(first.sum()),
            solved_all_seeds=int(success.all(0).sum()),
            first_per_seed=first.sum(1).tolist(),
            cost=float(np.where(success, hits, 50).mean()),
            misses=[
                dict(seed=SEEDS[i], row=rows[j][0], episode=rows[j][1], start=rows[j][2])
                for i, j in np.argwhere(~success)
            ],
        )
        print(tag, result[tag])
    diff = {
        tag: {
            k: compare(a, b) for k, a, b in zip(["full", "first"], scores["covered"], scores[tag])
        }
        for tag in tags
        if tag != "covered"
    }
    print(diff)
    return dict(
        primary="covered",
        episodes=len(rows),
        n=len(rows) * len(SEEDS),
        seeds=SEEDS,
        outcomes=result,
        differences=diff,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="+", default=["bridge", "covered", "covered_control"])
    p.add_argument("--out")
    o = p.parse_args()
    result = report(o.tags)
    if o.out:
        save_result(o.out, result)
