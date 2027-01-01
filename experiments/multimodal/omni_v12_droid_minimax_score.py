"""Predefine the loss comparison and score the previously unseen lab once."""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_droid_minimax as module
from .omni_v12_droid_arc import SEEDS, path, score
from .omni_v12_droid_grasp_cache import EXTRA, STAGE, merge
from .omni_v12_droid_path_cache import SHARDS, UP, digest, load, save
from .omni_v12_droid_path_score import benchmark_answers, benchmark_inputs

ARMS = ["limit_all", "mean_all"]
RESULT = STAGE / "loss_comparison"


def lock():
    spec = dict(
        source=digest(Path(__file__)),
        module=digest(Path(module.__file__)),
        shards=SHARDS + EXTRA,
        reference=digest(UP / "traj_metrics.py"),
        steps=3500,
        seeds=SEEDS,
        arms=ARMS,
        contrast="limit_all minus mean_all",
        first="unseen",
        secondary=["fresh", "bench"],
    )
    f = RESULT / "design.json"
    if f.exists():
        assert load(f) == spec
    else:
        save(f, spec)
    return spec


def models(spec):
    ids = set()
    untouched = set()
    allsites = set()
    for nr in spec["shards"]:
        for role, sid, view, site, t in load(STAGE / f"triplets_{nr:02}.json")["rows"]:
            if role == "train":
                assert site != 8
                ids.add(sid)
                allsites.add(site)
            elif role == "unseen":
                assert site == 8 and nr in EXTRA
                untouched.add(sid)
    assert ids.isdisjoint(untouched) and len(untouched) >= 800
    sha = {}
    for name in ARMS:
        p = STAGE / name
        cfg = load(p / "plan.json")
        for k in ["steps", "shards", "seeds"]:
            assert spec[k] == cfg[k]
        assert cfg["minimax"] == (name == ARMS[0]) and cfg["code"] == spec["module"]
        assert cfg["sources"] == {str(i): digest(STAGE / f"triplets_{i:02}.json") for i in spec["shards"]}
        for s in SEEDS:
            ck = p / f"fit_{s}.pt"
            h = digest(ck)
            assert h == load(ck.with_suffix(".json"))["weights"]
            sha[f"{name}/fit_{s}"] = h
    obj = dict(
        design=digest(RESULT / "design.json"),
        weights=sha,
        train_episodes=len(ids),
        train_sites=len(allsites),
        unseen=len(untouched),
    )
    f = RESULT / "fits.json"
    if f.exists():
        assert load(f) == obj
    else:
        save(f, obj)
    print("locked", len(ids), len(allsites), len(untouched))
    return ids


@torch.inference_mode()
def evaluate(panel, used):
    sys.path.insert(0, str(UP))
    from traj_metrics import frechet_skill_over_floor

    if panel == "bench":
        x, records = benchmark_inputs()
    else:
        x, gt, records = merge(EXTRA, "unseen" if panel == "unseen" else "reserve")
        assert set(records).isdisjoint(used)
    assert x.shape[1] == 2
    preds = {}
    for k in ARMS:
        for s in SEEDS:
            model = module.Contact()
            ck = STAGE / k / f"fit_{s}.pt"
            model.load_state_dict(torch.load(ck, weights_only=True, map_location="cpu"))
            model.eval()
            model.to("cuda", memory_format=torch.channels_last)
            torch.cuda.synchronize()
            tic = time.perf_counter()
            actions, c = [
                torch.cat(a).cpu().numpy()
                for a in zip(*(model(b.cuda())[:2] for b in torch.as_tensor(x).split(96)))
            ]
            preds[f"{k}_{s}"] = (path(c, actions), (time.perf_counter() - tic) * 1000 / len(x))
    if panel == "bench":
        gt = benchmark_answers()
    d = RESULT / panel
    save(
        d / "clips.json", dict(models=digest(RESULT / "fits.json"), gt=gt[..., :3].tolist(), records=records)
    )
    for name, (a, ms) in preds.items():
        skill, floor = score(a, gt)
        if panel == "bench":
            native = [frechet_skill_over_floor(b, r)[0] for b, r in zip(a, gt, strict=True)]
            np.testing.assert_allclose(skill, native, atol=1e-9)
        print(
            panel,
            name,
            len(gt),
            "mean",
            round(float(np.nanmean(skill)) * 100, 2),
            "median",
            round(float(np.nanmedian(skill)) * 100, 2),
        )
        save(
            d / f"{name}.json",
            dict(
                artifact=digest(d / "clips.json"),
                a=a[..., :3].tolist(),
                f=floor.tolist(),
                skill=[float(v) if np.isfinite(v) else None for v in skill],
                batch_ms=ms,
            ),
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    design = lock()
    if "--design" not in sys.argv:
        used = models(design)
        for panel in ["unseen", "fresh", "bench"]:
            evaluate(panel, used)
