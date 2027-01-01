"""Can demonstration context recover a shift in end-effector path statistics?
Support recordings and queries are different whole episodes. This adaptation
uses measured past pose deltas and must be reported outside the two-frame test.
"""

import sys
from pathlib import Path

import numpy as np
import torch

from .omni_v12_droid_arc import SEEDS, dataset_index, score
from .omni_v12_droid_grasp_bridge import Bridge, backbone, curves, encode
from .omni_v12_droid_grasp_cache import EXTRA, SHARDS, STAGE, merge
from .omni_v12_droid_path_cache import digest, load, save

OUT = STAGE / "context"
P = STAGE / "expanded"
NEW = [28, 29]


def design():
    prior = load(P / "unseen/clips.json")
    rng = np.random.default_rng(44721)
    plan = dict(
        sha=digest(Path(__file__)),
        extra=NEW,
        support=digest(P / "unseen/clips.json"),
        primary="32 recordings, fitted residual motion versus raw",
        control="blind mean, bias only, permuted pairs",
        sets=[rng.choice(len(prior["records"]), 32, replace=False).tolist() for _ in range(10)],
    )
    f = OUT / "plan.json"
    if f.exists():
        assert load(f) == plan
    else:
        save(f, plan)
    return prior, plan


def calibrate(pred, support, truth, kind):
    # Work in physical distances, then fit a six-dimensional effect of the
    # predicted grasp and final displacement. Shrink toward the frozen path.
    if kind == "blind":
        return np.broadcast_to(truth.mean(0), pred.shape)
    if kind == "roll":
        truth = np.roll(truth, 1, axis=0)
    residual = truth - support
    b = residual.mean(0)
    if kind == "bias":
        return pred + b
    features = lambda u: u[:, [17, 35]].reshape(len(u), 6)
    origin = features(support).mean(0)
    x = features(support) - origin
    y = (residual - b).reshape(len(x), -1)
    coeff = np.linalg.solve(x.T @ x + 0.10 * np.eye(6), x.T @ y)
    return pred + b + ((features(pred) - origin) @ coeff).reshape(pred.shape)


def increments(seq):
    return np.diff(seq, axis=1, prepend=np.zeros_like(seq[:, :1]))


@torch.inference_mode()
def evaluate(old, plan):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    dataset_index(SHARDS + EXTRA + NEW)
    x, gt, records = merge(NEW, "unseen")
    assert len(records) > 100 and set(records).isdisjoint(old["records"])
    assert all(
        q[3] == 8 for n in NEW for q in load(STAGE / f"triplets_{n:02}.json")["rows"] if q[0] == "unseen"
    )
    gt = gt[:, :, :3].astype(float)
    true = np.array(old["gt"]).cumsum(1)
    targets = {}
    for s in SEEDS:
        m = backbone(s)
        z, p, c = encode(m, x)
        net = Bridge().cuda()
        file = P / f"predict_{s}.pt"
        assert digest(file) == load(P / "unseen/plan.json")["weights"][f"predict_{s}"]
        net.load_state_dict(torch.load(file, weights_only=True, map_location="cuda"))
        a = curves(m, net, z, p, c)["bridge"][:, :, :3].cumsum(1)
        past = load(P / f"unseen/predict_{s}_bridge.json")
        assert past["clips"] == plan["support"]
        targets[s] = (a, np.array(past["actions"])[:, :, :3].cumsum(1))
    save(OUT / "clips.json", dict(plan=digest(OUT / "plan.json"), records=records, gt=gt.tolist()))
    for s, (pred, reference) in targets.items():
        v, h = score(increments(pred), gt)
        assert np.isfinite(v).all()
        print(s, "frozen", len(v), round(100 * v.mean(), 2))
        save(
            OUT / f"raw_{s}.json",
            dict(
                inputs=digest(OUT / "clips.json"),
                trajectory=pred.tolist(),
                scores=v.tolist(),
                radius=h.tolist(),
            ),
        )
        for n in [8, 32]:
            kset = ["blind", "bias", "ridge", "roll"]
            results = {k: [] for k in kset}
            for group in plan["sets"]:
                ids = group[:n]
                for k in kset:
                    a = calibrate(pred, reference[ids], true[ids], k)
                    r, _ = score(increments(a), gt)
                    assert np.isfinite(r).all()
                    results[k].append(r.tolist())
            print(s, n, {k: round(np.mean(r) * 100, 2) for k, r in results.items()})
            save(OUT / f"context_{s}_{n}.json", dict(frozen=digest(OUT / f"raw_{s}.json"), scores=results))


if __name__ == "__main__":
    old, plan = design()
    if "--design" not in sys.argv:
        evaluate(old, plan)
