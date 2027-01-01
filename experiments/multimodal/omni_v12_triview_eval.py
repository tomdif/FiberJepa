"""Same frozen models on disjoint three-camera and two other recording panels.

Measure next-action prediction with an ordinary goal and an intervention
on goal time within each recording. All three DROID views are evaluated
independently and averaged per demonstration before inference.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_chord_direct as method
from . import omni_v12_triview_reserve as more
from .omni_v12_cache import file_digest, save_json

read = more.read
OUT = more.OUT.parent / "triview_eval"
HOME = Path("scratch/v12_triplets")
META = HOME / "results/multimodal/omni_v12/triview_cameras"
FILES = HOME / "scratch/v12_triview_windows"
WIDTH = 24
NAMES = ["chord", "plain", "innovation", "blind", "response"]
VIEWS = ["exterior", "other", "wrist"]


def sources():
    p = read(META / "plan.json")
    assert p["cameras"] == ["exterior_1_left", "exterior_2_left", "wrist_left"]
    spec = {}
    for j in range(2):
        reference = None
        for v in VIEWS:
            key = f"batch{j}_{v}"
            path = META / (key + ".json")
            d = read(path)
            assert d["plan"] == file_digest(META / "plan.json") and d["name"] == key
            if reference is None:
                reference = d
            for name in ("ids", "offsets", "evidence"):
                assert reference[name] == d[name]
            spec[key] = dict(input=d["sha"], ids=d["ids"], starts=d["offsets"], meta=file_digest(path))
    reg = read(more.OUT / "plan.json")
    assert reg["code"] == file_digest(Path(more.__file__)) and reg["reader"] == file_digest(
        Path(more.held.__file__)
    )
    return {**spec, **reg["registry"]}


def get(k, reg):
    if k in more.held.EXTRA:
        assert file_digest(more.held.archive(k)) == reg["input"]
        return more.held.get_data(k, reg)
    path = FILES / (k + ".npz")
    assert file_digest(path) == reg["input"]
    with np.load(path, allow_pickle=False) as z:
        assert z["episode"].tolist() == reg["ids"] and z["offset"].tolist() == reg["starts"]
        return z["rgb"], z["commands"]


def batch(net, name, rgb, previous, mask):
    # Forward windows use images 3,4,10 or 4,5,9. In the second window
    # image 1 is as far in the past as image 9 is in the future.
    n = len(rgb)
    seq = [1, 3, 4, 5, 9, 10]
    raw = torch.from_numpy(rgb[:, seq].copy().reshape(-1, 112, 112, 3)).cuda()
    past, a, b, c, d, e = net.encoder(raw).float().reshape(n, len(seq), -1).unbind(1)
    yes = b.new_ones((n, 1))
    no = b.new_zeros((n, 1))
    outputs = dict(
        long=net(a, b, e, previous[:, 0], mask, yes, name),
        empty=net(a, b, e, previous[:, 0], mask, no, name),
        short=net(b, c, d, previous[:, 1], mask, yes, name),
        backwards=net(b, c, past, previous[:, 1], mask, yes, name),
        same=net(b, c, c, previous[:, 1], mask, yes, name),
    )
    if name == "innovation":
        outputs["history"] = net(a, b, e, previous[:, 0], mask, yes, "inertia")
    return outputs


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.09)
    models, weights = method.load()
    previous, ids = method.reference.reference.load()
    models.update(previous)
    weights.update(ids)
    assert set(models) == set(weights) == set(NAMES)
    models = {k: models[k] for k in NAMES}
    weights = {k: weights[k] for k in NAMES}
    groups = sources()
    parents = [META / "plan.json", more.OUT / "plan.json"]
    modules = [
        method,
        method.reference,
        method.reference.reference,
        method.policy,
        method.policy.prior,
        method.policy.visual,
    ]
    book = dict(
        code=file_digest(Path(__file__)),
        source=[file_digest(Path(v.__file__)) for v in modules],
        parents=[file_digest(p) for p in parents],
        models=weights,
        registry=groups,
        width=WIDTH,
        criterion="One trial per reserved window and camera with each of five frozen nine-source fits. Primary recorded error is RMSE for the next four commands at time 4 using image 10 as goal. Compare with last-command repetition, the history-only predictor and the policy without preceding data. Next, at time 5 compare goal 9 with goal 1 and goal 5 of the same recording, each assessed against the actual following command block. Bootstrap recordings, pairing all camera views. Report each source separately. Known sources, no new training. No hardware actions. Complete all panels before comparison.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    if path.exists():
        assert read(path) == book
    else:
        save_json(path, book)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for k, reg in groups.items():
        dest = OUT / (k + ".json")
        if dest.exists():
            assert read(dest)["plan"] == lock
            continue
        tic = time.monotonic()
        x, u = get(k, reg)
        n = len(reg["ids"])
        d = u.shape[-1]
        assert 1 <= d <= 8 and x.shape[:2] == (n, 11) and u.shape == (n, 10, 4, d) and np.isfinite(u).all()
        rows = []
        for i in range(0, n, WIDTH):
            z = np.stack([method.resize(row) for row in x[i : i + WIDTH]])
            prior = torch.from_numpy(u[i : i + WIDTH, 3:5].copy()).cuda().float().clamp(-1, 1)
            prior = torch.nn.functional.pad(prior, (0, 8 - d))
            mask = prior.new_zeros(len(z), 8)
            mask[:, :d] = 1.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                predictions = {
                    m: {v: p[:, :, :d].cpu().numpy() for v, p in batch(head, m, z, prior, mask).items()}
                    for m, head in models.items()
                }
            for r, images in enumerate(z):
                q = i + r
                rows.append(
                    dict(
                        id=reg["ids"][q],
                        i=q,
                        img=more.held.f.sha(images),
                        raw=u[q, 3:6].tolist(),
                        pred={
                            m: {s: value[r].tolist() for s, value in scores.items()}
                            for m, scores in predictions.items()
                        },
                    )
                )
        save_json(dest, dict(plan=lock, name=k, rows=rows, seconds=time.monotonic() - tic))
        print(k, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
