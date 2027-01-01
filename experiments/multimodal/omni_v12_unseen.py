"""Log a fixed-panel action retrieval study outside every shared-head training source.

Domain selection is restricted to the archive reader. The frozen v10 world,
the switch, the common descriptor, and the three head weights are fixed before
extraction. No parameters or goal-planner calls are made here.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_foundation_eval as f
from . import omni_v12_motion_check as study
from . import omni_v12_motion_train as m
from . import omni_v12_recourse_eval as get
from . import omni_v12_relative_eval as optic
from .omni_v12_cache import file_digest, save_json

OUT = m.OUT / "unseen"
IN = Path("scratch/v12_unseen")
FILES = {
    "fourroom": "fourroom",
    "ant": "ant",
    "libero_rgb": "libero",
    "libero_wrist": "libero",
    "cria_rgb": "cria",
}
SEED = 29365077
N = 150


def datafile(t):
    if "_" in t:
        return Path("scratch/joint") / FILES[t] / "test.npz"
    return IN / f"scratch/v12_unfamiliar/{t}.npz"


def manifest(t):
    return IN / f"results/multimodal/omni_v12/unfamiliar/{t}.json"


def index(t, digest):
    if "_" not in t:
        meta = f.read(manifest(t))
        assert meta["seed"] == SEED and meta["sha"] == digest
        return dict(
            ids=meta["ids"],
            starts=meta["starts"],
            lengths=meta["lengths"],
            meta=file_digest(manifest(t)),
            input=digest,
        )
    with np.load(datafile(t), allow_pickle=False) as a:
        ep = a["episode"]
        steps = a["step"]
        ordered, index, lengths = np.unique(ep, return_index=True, return_counts=True)
        assert np.all(lengths >= 41) and (np.diff(ep) != 0).sum() == len(ordered) - 1
        assert (np.diff(steps)[np.diff(ep) == 0] == 1).all()
        assert np.isfinite(a["action"]).all()
        rng = np.random.default_rng(SEED)
        use = np.sort(rng.choice(len(lengths), N, replace=False))
        offsets = [int(rng.integers(lengths[k] - 40)) for k in use]
        return dict(
            ids=ordered[use].tolist(),
            starts=offsets,
            lengths=lengths.tolist(),
            positions=use.tolist(),
            rows=index[use].tolist(),
            input=digest,
        )


def get_data(t, registry):
    with np.load(datafile(t), allow_pickle=False) as a:
        if "_" not in t:
            assert registry["ids"] == a["episode"].tolist() and registry["starts"] == a["offset"].tolist()
            return a["rgb"], a["commands"]
        view = t.split("_")[-1]
        base = np.array(registry["rows"]) + registry["starts"]
        ep = a["episode"]
        assert ep[base].tolist() == registry["ids"] == ep[base + 40].tolist()
        x = a[view][base[:, None] + np.arange(0, 41, 4)]
        u = a["action"][base[:, None] + np.arange(40)].reshape(len(base), 10, 4, -1)
        return x, u


def input_plan():
    registry = {}
    for t in FILES:
        digest = registry["libero_rgb"]["input"] if t == "libero_wrist" else file_digest(datafile(t))
        registry[t] = index(t, digest)
    assert registry["libero_rgb"] == registry["libero_wrist"]
    return registry


def checked():
    source = m.ROOT / "plan.json"
    cfg = f.read(source)
    assert (
        cfg["model"] == get.WEIGHT
        and cfg["code"] == file_digest(Path(m.__file__))
        and cfg["head"] == file_digest(Path(m.h.__file__))
    )
    models = {}
    for seed in cfg["seeds"]:
        row = f.read(m.ROOT / f"seed_{seed}.json")
        assert row["plan"] == file_digest(source) and row["sha"] == file_digest(m.ROOT / f"seed_{seed}.pt")
        models[str(seed)] = row["sha"]
    return models


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.15)
    f.seed(8435)
    net, ssl = get.load()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    models = checked()
    inputs = input_plan()
    spec = dict(
        model=get.WEIGHT,
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(mod.__file__))
            for k, mod in dict(
                motion_match=study.study,
                motion_check=study,
                reliability=study.test,
                recourse_eval=get,
                flux=study.study.calculator,
                relative_motion=optic.geometry,
                relative_eval=optic,
                motion_train=m,
                motion_head=m.h,
            ).items()
        },
        models=models,
        training=file_digest(m.ROOT / "plan.json"),
        registry=inputs,
        seed=SEED,
        n=N,
        criterion="Evaluate all three fixed heads and the same strictly causal switch on every domain. One random contiguous 41-frame window per randomly chosen episode, every fourth image and four commands at native cadence. Rank six candidates with fractional tie credit. Primary improvement versus base for each camera and domain with per-fit losses. Check shifted context, hidden context, reversed command sign, previous visual change, speed-only and optical comparisons. Group recordings for paired intervals and keep LIBERO cameras together. Rejection for any loss. Complete all panels before analysis. No action recoding, environment feedback, labels or simulator observations. No claim of independence from encoder pretraining or prior studies.",
    )
    if path.exists():
        assert f.read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for t, reg in inputs.items():
        tic = time.monotonic()
        dest = OUT / t
        dest.mkdir(exist_ok=True)
        x, u = get_data(t, reg)
        assert (
            x.dtype == np.uint8
            and len(x) == N
            and x.shape[1] == 11
            and u.shape[:3] == (N, 10, 4)
            and 0 < u.shape[-1] <= 8
            and np.isfinite(u).all()
        )
        for i, (rgb, cmd) in enumerate(zip(x, u, strict=True)):
            out = dest / f"case_{i:03}.json"
            if out.exists():
                assert f.read(out)["plan"] == lock
                continue
            images = np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR) for a in rgb])
            earlier = net.vision_disreg.encode_patches(
                ssl.encode_rgb_world(torch.from_numpy(images[:5]))[1]
            ).float()
            report = study.test.check(
                net, earlier, torch.as_tensor(cmd[:4], device=earlier.device).float().clamp(-1.0, 1.0)
            )
            choice = study.conservative(torch.tensor(report["copy"]), torch.tensor(report["distances"]))
            record = study.study.row(net, ssl, images, cmd, i)
            z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(images))[1]).float()
            feats = optic.geometry.descriptor(z)
            feats["optical"] = optic.optic(images)
            save_json(
                out,
                dict(
                    plan=lock,
                    domain=t,
                    i=i,
                    episode=reg["ids"][i],
                    start=reg["starts"][i],
                    trust=report,
                    selection=choice,
                    features={k: v.cpu().tolist() for k, v in feats.items()},
                    **record,
                ),
            )
        print("complete", t, len(x), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
