"""Log the frozen weights once per evaluation image for local comparisons.

No action selection, temporal ordering or test labels enter the maps.
Score the cached query errors in an independent CPU pass.
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_horizon_fit as training
from . import omni_v12_ordinal_order as study
from . import omni_v12_outcomes as held
from . import omni_v12_patch_errors as patches
from .omni_v12_cache import file_digest, save_json

f = held.f
OUT = training.OUT.parent / "horizon_check"
CACHE = Path("scratch/v12_horizon_check")


def load():
    path = training.OUT / "plan.json"
    spec = f.read(path)
    assert spec["model"] == held.get.WEIGHT and spec["code"] == file_digest(Path(training.__file__))
    assert spec["method"] == file_digest(Path(training.score.__file__))
    assert spec["ordinal"] == file_digest(Path(training.score.ordinal.__file__))
    hashes = {}
    models = {}
    for k in spec["kinds"]:
        for s in spec["seeds"]:
            key = f"{k}_{s}"
            ck = training.OUT / k / f"seed_{s}.pt"
            report = f.read(ck.with_suffix(".json"))
            assert report["plan"] == file_digest(path) and report["sha"] == file_digest(ck)
            raw = torch.load(ck, weights_only=True, map_location="cpu")
            assert raw["plan"] == report["plan"] and raw["method"] == k and raw["seed"] == s
            net = training.score.ordinal.Ordinal()
            net.load_state_dict(raw["state"])
            hashes[key] = report["sha"]
            models[key] = net.eval().requires_grad_(False).cuda()
    assert len(models) == 6
    return models, hashes


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.15)
    f.seed(8435)
    net, ssl = held.get.load()
    models, hashes = load()
    parent = held.OUT / "plan.json"
    prior = f.read(parent)
    assert prior["model"] == held.get.WEIGHT and prior["code"] == file_digest(Path(held.__file__))
    registry = held.input_plan()
    assert registry == prior["registry"]
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    plan = dict(
        model=prior["model"],
        parent=file_digest(parent),
        code=file_digest(Path(__file__)),
        weights=hashes,
        training=file_digest(training.OUT / "plan.json"),
        timing=file_digest(study.OUT / "plan.json"),
        errors=file_digest(patches.OUT / "plan.json"),
        criterion="Reproduce the same ordering tests and per-patch command matching tests without any change to their observations. Primary method uses both objectives. Compare against the original frozen unweighted cost and the same expanded replay with only the ordering term. Include spatially shifted maps, all three training seeds and losses. Development only. This combines additional training sources, not a zero-shot result on those sources.",
    )
    if path.exists():
        assert f.read(path) == plan
    else:
        save_json(path, plan)
    lock = file_digest(path)
    for t, reg in registry.items():
        dest = OUT / (t + ".json")
        bundle = CACHE / (t + ".npz")
        if dest.exists():
            assert file_digest(bundle) == f.read(dest)["sha"]
            assert f.read(dest)["plan"] == lock
            continue
        x, u = held.get_data(t, reg)
        rows = []
        values = []
        first, last = torch.triu_indices(11, 11, offset=1, device="cuda")
        for i, rgb in enumerate(x):
            src = held.OUT / t / f"case_{i:03}.json"
            prev = f.read(src)
            images = np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR) for a in rgb])
            assert prev["images"] == f.sha(images) and prev["plan"] == plan["parent"] and prev["i"] == i
            np.testing.assert_array_equal(u[i], prev["actions"])
            z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(images))[1]).float()
            weights = torch.stack([model(z) for model in models.values()])
            energy = (z[first] - z[last]).square().mean(-1)
            assert weights.shape == (6, 11, 256) and energy.shape == (55, 256)
            values.append([weights.cpu().numpy(), energy.cpu().numpy()])
            rows.append(dict(i=i, episode=prev["episode"], original=file_digest(src)))
        assert not bundle.exists()
        tmp = bundle.with_suffix(".part.npz")
        np.savez(tmp, **{k: np.stack(v) for k, v in zip(["weights", "energy"], zip(*values), strict=True)})
        tmp.rename(bundle)
        save_json(dest, dict(plan=lock, source=t, rows=rows, sha=file_digest(bundle)))
        print(t, len(rows), flush=True)


if __name__ == "__main__":
    run()
