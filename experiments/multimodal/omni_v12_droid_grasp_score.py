"""Score frozen hidden-frame models on left-camera clips. Never run a robot."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_droid_grasp_bridge as bridge
from .omni_v12_droid_arc import SEEDS, score
from .omni_v12_droid_grasp_cache import STAGE, merge
from .omni_v12_droid_path_cache import SHARDS, UP, digest, load, save
from .omni_v12_droid_path_score import benchmark_answers, benchmark_inputs


@torch.no_grad()
def main(name, panel):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    fit = STAGE / name
    cfg = load(fit / "plan.json")
    assert cfg["source"] == digest(Path(bridge.__file__))
    assert cfg["receipts"] == {str(i): digest(STAGE / f"triplets_{i:02}.json") for i in cfg["shards"]}
    ck = {f"{k}_{s}": digest(fit / f"{k}_{s}.pt") for s in SEEDS for k in ["predict", "control"]}
    assert all(v == load(fit / f"{k}.json")["weights"] for k, v in ck.items())
    plan = dict(
        panel=panel,
        training=digest(fit / "plan.json"),
        weights=ck,
        source=digest(Path(__file__)),
        metric=digest(UP / "traj_metrics.py"),
        primary="predict/bridge",
    )
    out = fit / panel
    if (out / "plan.json").exists():
        assert load(out / "plan.json") == plan
    else:
        save(out / "plan.json", plan)
    sys.path.insert(0, str(UP))
    from traj_metrics import frechet_skill_over_floor

    if panel == "bench":
        images, records = benchmark_inputs()
    else:
        shards = cfg["shards"] if panel == "reserve" else [nr for nr in cfg["shards"] if nr not in SHARDS]
        images, gt, records = merge(shards, "unseen" if panel == "unseen" else "reserve")
        train = {
            sid
            for nr in cfg["shards"]
            for role, sid, i, site, t in load(STAGE / f"triplets_{nr:02}.json")["rows"]
            if role == "train"
        }
        assert train.isdisjoint(records)
    assert images.shape[1] == 2
    plans = {}
    for s in SEEDS:
        frozen = bridge.backbone(s)
        z, p, c = bridge.encode(frozen, images)
        for k in ["predict", "control"]:
            net = bridge.Bridge().cuda()
            net.load_state_dict(torch.load(fit / f"{k}_{s}.pt", map_location="cuda", weights_only=True))
            for method, a in bridge.curves(frozen, net, z, p, c).items():
                if k == "control" and method != "bridge":
                    continue
                plans[f"{k}_{s}_{method}"] = a
    if panel == "bench":
        gt = benchmark_answers()
    save(out / "clips.json", dict(plan=digest(out / "plan.json"), records=records, gt=gt[..., :3].tolist()))
    for key, a in plans.items():
        skill, h = score(a, gt)
        if panel == "bench":
            upstream = np.array([frechet_skill_over_floor(x, y)[0] for x, y in zip(a, gt, strict=True)])
            np.testing.assert_allclose(skill, upstream, atol=1e-9)
            skill = upstream
        print(
            panel,
            key,
            len(a),
            round(float(np.nanmean(skill)) * 100, 2),
            "median",
            round(float(np.nanmedian(skill)) * 100, 2),
        )
        assert np.isfinite(skill).all()
        save(
            out / f"{key}.json",
            dict(
                clips=digest(out / "clips.json"), actions=a.tolist(), skill=skill.tolist(), radius=h.tolist()
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--panel", required=True, choices=["reserve", "bench", "fresh", "unseen"])
    args = p.parse_args()
    main(args.name, args.panel)
