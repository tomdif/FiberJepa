"""Frame-disjoint video replication on the original recorded test episodes.
Freeze the rows for every split and lock global coefficients before extraction.
A new pair has no frame in common with another pair or the first video study.
"""

import gc
from pathlib import Path

import numpy as np
import torch

from fiberjepa import omni_v6

from . import omni_v12_diagnose as diag
from . import omni_v12_forecast as forecast
from . import omni_v12_foundation_eval as f
from .omni_v12_cache import file_digest, save_json

ROOT = diag.OUT / "new_clips"
FOLDER = Path("scratch/v12_fresh_video")
LIMIT = 512
SEED = 7456653


def choose(ep, st, old, rng):
    eligible = (ep[:-15] == ep[15:]) & (st[15:] == st[:-15] + 15)
    for i in old:
        eligible[max(0, i - 15) : i + 16] = False
    pool = []
    for i in np.flatnonzero(eligible):
        if not pool or i >= pool[-1] + 16:
            pool.append(i)
    # Prioritize one independent pair per episode and unseen episodes.
    pool = rng.permutation(pool)
    ids, first = np.unique(ep[pool], return_index=True)
    new = ~np.isin(ids, ep[old])
    ranked = np.r_[
        rng.permutation(first[new]),
        rng.permutation(first[~new]),
        rng.permutation(np.setdiff1d(np.arange(len(pool)), first)),
    ]
    rows = np.sort(pool[ranked[:LIMIT]])
    assert len(rows) >= 128 and np.min(np.diff(rows)) >= 16
    assert np.min(abs(rows[:, None] - old[None, :])) >= 16
    return rows


def lock():
    dst = ROOT / "plan.json"
    old = diag.OUT / "diagnose.json"
    coefs = diag.OUT / "forecast/plan.json"
    r = f.read(old)
    cfg = f.read(coefs)
    assert cfg["code"] == file_digest(Path(forecast.__file__)) and cfg["model"] == f.WEIGHT
    assert r["code"] == file_digest(Path(diag.__file__))
    rowmap = {}
    for no, (k, (domain, split, seed)) in enumerate(diag.VI.items()):
        src = diag.JOINT / domain / (split + ".npz")
        with np.load(src, allow_pickle=False) as db:
            prev, episodes = diag.sample(db, seed, 15)
            assert prev.tolist() == r["video"][k]["rows"]
            ep = db["episode"]
            idx = choose(ep, db["step"], prev, np.random.default_rng(SEED + no))
            rowmap[k] = dict(
                rows=idx.tolist(),
                episodes=ep[idx].tolist(),
                prior=len(set(ep[idx].tolist()) & set(episodes.tolist())),
                distinct=len(set(ep[idx].tolist())),
            )
    spec = dict(
        code=file_digest(Path(__file__)),
        model=f.WEIGHT,
        coef=file_digest(coefs),
        old=file_digest(old),
        seed=SEED,
        splits=rowmap,
        primary="quarters",
        secondary="joint",
        version=omni_v6.VJEPA2_L_ID,
        criterion="Primary must beat persistence and original blind prediction in each of five splits. Measure by episode as well as clip. Do not treat repeated episodes as independent. No state, no refitting.",
    )
    if dst.exists():
        assert f.read(dst) == spec
    else:
        save_json(dst, spec)
    return rowmap, {k: torch.tensor(v, device="cuda") for k, v in cfg["coef"].items()}


def extract(backbone, k, rows):
    path = FOLDER / (k + ".npz")
    plan = file_digest(ROOT / "plan.json")
    domain, split, _ = diag.VI[k]
    if not path.exists():
        with np.load(diag.JOINT / domain / (split + ".npz"), allow_pickle=False) as ds:
            x = ds["rgb"]

            def video(ids):
                v = torch.from_numpy(x[ids[:, None] + np.arange(8)])
                a = backbone.encode_clips(v)
                return torch.stack([s.mean(1) for s in a.chunk(16, dim=1)], dim=1).half().cpu().numpy()

            features = [
                np.concatenate([video(rows[i : i + 16] + off) for i in range(0, len(rows), 16)])
                for off in (0, 8)
            ]
            actions = np.zeros((len(rows), 4, 8), np.float32)
            mask = np.zeros((len(rows), 8), np.float32)
            if "action" in ds.files:
                a = ds["action"].astype(np.float32)
                width = min(8, a.shape[1])
                u = a[rows[:, None] + 7 + np.arange(8), :width].reshape(len(rows), 4, 2, width).mean(2)
                actions[:, :, :width] = u.clip(-1.0, 1.0)
                mask[:, :width] = 1.0
            scratch = path.with_suffix(".part.npz")
            np.savez(
                scratch,
                v_past=features[0],
                v_fut=features[1],
                act_blk=actions,
                act_mask=mask,
                rows=rows,
                plan=plan,
            )
            scratch.replace(path)
    with np.load(path, allow_pickle=False) as z:
        assert np.array_equal(rows, z["rows"]) and str(z["plan"]) == plan
    print(k, len(rows), "frozen", flush=True)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.22)
    f.seed(8719212)
    FOLDER.mkdir(exist_ok=True)
    ROOT.mkdir(exist_ok=True)
    plan, weights = lock()
    backbone = omni_v6.PureSSLVJepa2Backbone(omni_v6.VJEPA2_L_ID)
    for k, v in plan.items():
        extract(backbone, k, np.array(v["rows"]))
    del backbone
    gc.collect()
    torch.cuda.empty_cache()
    model = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=False).model
    net = model.omni6.video.eval().requires_grad_(False)

    def inputs(k):
        with np.load(FOLDER / (k + ".npz"), allow_pickle=False) as d:
            return tuple(
                torch.from_numpy(d[name]).cuda().float()
                for name in ("v_past", "v_fut", "act_blk", "act_mask")
            )

    from unittest.mock import patch

    with patch.object(forecast, "read", inputs):
        for k in plan:
            path = ROOT / (k + ".json")
            if path.exists():
                assert f.read(path)["plan"] == file_digest(ROOT / "plan.json")
                continue
            scores = forecast.eval_set(net, k, weights)
            save_json(
                path,
                dict(
                    plan=file_digest(ROOT / "plan.json"), source=file_digest(FOLDER / (k + ".npz")), **scores
                ),
            )


if __name__ == "__main__":
    run()
