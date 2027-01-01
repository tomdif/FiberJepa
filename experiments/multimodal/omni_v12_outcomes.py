"""Apply all locked visual target methods on additional logged camera panels.
The image and action loaders have access only to the required channels.
All domain-specific code is limited to reading the archives.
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
from . import omni_v12_target_fit as variants
from . import omni_v12_unseen as previous
from .omni_v12_cache import file_digest, save_json

OUT = m.OUT / "outcomes"
IN = Path("scratch/v12_frozen_targets")
STATIC = [*f.TASKS, "held_wrist", "batch0_exterior", "batch0_wrist", "batch1_exterior", "batch1_wrist"]
EXTRA = {
    "libero_rgb": "libero/new_tasks",
    "libero_wrist": "libero/new_tasks",
    "cria_rgb": "cria/novel_contact",
}
SEED = 92893817
N = 192


def archive(t):
    return Path("scratch/joint") / (EXTRA[t] + ".npz")


def input_plan():
    records = {}
    for t in STATIC:
        path = IN / (t + ".json")
        spec = f.read(path)
        assert file_digest(IN / (t + ".npz")) == spec["sha"]
        records[t] = dict(
            meta=file_digest(path),
            input=spec["sha"],
            ids=spec["ids"],
            starts=spec["offsets"] if "offsets" in spec else spec["starts"],
        )
    for k in range(2):
        left = records[f"batch{k}_exterior"]
        right = records[f"batch{k}_wrist"]
        assert left["ids"] == right["ids"] and left["starts"] == right["starts"]
    for t in EXTRA:
        path = archive(t)
        with np.load(path, allow_pickle=False) as data:
            ep = data["episode"]
            step = data["step"]
            ids, first, counts = np.unique(ep, return_index=True, return_counts=True)
            assert (np.diff(ep) != 0).sum() == len(ids) - 1
            assert (np.diff(step)[np.diff(ep) == 0] == 1).all()
            rng = np.random.default_rng(SEED)
            pool = np.flatnonzero(counts >= 41)
            use = np.sort(rng.choice(pool, N, replace=False))
            starts = [int(rng.integers(counts[i] - 40)) for i in use]
            records[t] = dict(
                input=file_digest(path),
                ids=ids[use].tolist(),
                positions=use.tolist(),
                starts=starts,
                rows=first[use].tolist(),
                lengths=counts.tolist(),
            )
    assert records["libero_rgb"] == records["libero_wrist"]
    return records


def get_data(t, reg):
    if t in STATIC:
        with np.load(IN / (t + ".npz"), allow_pickle=False) as data:
            assert data["episode"].tolist() == reg["ids"] and data["offset"].tolist() == reg["starts"]
            return data["rgb"], data["commands"]
    with np.load(archive(t), allow_pickle=False) as data:
        base = np.array(reg["rows"]) + reg["starts"]
        assert data["episode"][base].tolist() == reg["ids"] == data["episode"][base + 40].tolist()
        x = data[t.split("_")[-1]][base[:, None] + np.arange(0, 41, 4)]
        u = data["action"][base[:, None] + np.arange(40)].reshape(len(base), 10, 4, -1)
    return x, u


def weights():
    base = variants.OUT
    plan = base / "plan.json"
    assert f.read(plan)["code"] == file_digest(Path(variants.__file__))
    assert f.read(plan)["parent"] == file_digest(m.ROOT / "plan.json")
    weights = {"latent": previous.checked()}
    for name in variants.REPRESENTATIONS:
        weights[name] = {}
        for s in m.SEEDS:
            path = base / name / f"seed_{s}.pt"
            info = f.read(path.with_suffix(".json"))
            assert info["plan"] == file_digest(plan) and file_digest(path) == info["sha"]
            weights[name][str(s)] = info["sha"]
    return weights


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.15)
    f.seed(8435)
    net, ssl = get.load()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    models = weights()
    inputs = input_plan()
    spec = dict(
        model=get.WEIGHT,
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(mod.__file__))
            for k, mod in dict(
                target_fit=variants,
                unseen=previous,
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
        target_plan=file_digest(variants.OUT / "plan.json"),
        training=file_digest(m.ROOT / "plan.json"),
        registry=inputs,
        seed=SEED,
        n=N,
        criterion="All nine locked fits with the same earlier copy-error switch and the same weights for every domain. Primary comparison is the joint 24-dimensional target versus world on newly sourced paired exterior and wrist recordings. Also require joint versus latent only, motion history, sign reversal, norm and shuffled anchors and losses. Report the smaller wrist test separately. Check retention on four additional simulation sets and transfer to new tasks and new contact splits. No learning or tuning. Camera pairs are matched by episode, the three fits are repeated measures, no pool of independent queries. Complete all groups before analysis. A regression blocks adoption.",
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
            and len(x) == len(reg["ids"])
            and x.shape[1] == 11
            and u.shape[:3] == (len(x), 10, 4)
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
