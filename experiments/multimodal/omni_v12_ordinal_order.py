"""Measure ordinal prediction on the frozen recordings. No control is inferred."""

from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_ordinal_plan as method
from . import omni_v12_outcomes as held
from .omni_v12_cache import file_digest, save_json

OUT = held.OUT.parent / "ordinal_order"
f = held.f


def order(z, models):
    steps = torch.arange(11, device=z.device)
    ref, end = torch.triu_indices(11, 11, offset=1, device=z.device)
    delta = (z[ref] - z[end]).square().mean(-1)
    count = len(delta)
    all_d = dict(open=delta.mean(-1))
    entropy = {}
    for s, model in models.items():
        w = model(z)
        entropy[str(s)] = float((w * torch.log(w)).mean())
        for name, factor in [("ordinal", w), ("rolled", w.roll(128, 1))]:
            all_d[f"{name}_{s}"] = (delta * factor[end]).mean(-1)
    assert len(steps) == 11 and count == 55 and list(all_d) == method.KINDS
    return dict(cost={k: v.tolist() for k, v in all_d.items()}, focus=entropy)


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.15)
    f.seed(8435)
    net, ssl = held.get.load()
    models, hashes = method.load()
    parent = held.OUT / "plan.json"
    prior = f.read(parent)
    assert prior["model"] == held.get.WEIGHT and prior["code"] == file_digest(Path(held.__file__))
    registry = held.input_plan()
    assert registry == prior["registry"]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    plan = dict(
        model=prior["model"],
        parent=file_digest(parent),
        code=file_digest(Path(__file__)),
        procedure=file_digest(Path(method.__file__)),
        weights=hashes,
        training=file_digest(method.training.OUT / "plan.json"),
        kinds=method.KINDS,
        criterion="Every recording and camera of the existing evaluation panel. For each of 165 triples, compare the first and second frame against the third. Count ties as half. Compare all three fixed fits, spatially shifted maps, and the plain unweighted latent mean square. Bootstrap recordings, averaging within record over triples, paired cameras and seeds. Independent of the separately reported control test, no threshold selection.",
    )
    if path.exists():
        assert f.read(path) == plan
    else:
        save_json(path, plan)
    lock = file_digest(path)
    for t, reg in registry.items():
        dest = OUT / (t + ".json")
        if dest.exists():
            assert f.read(dest)["plan"] == lock
            continue
        x, u = held.get_data(t, reg)
        rows = []
        for i, rgb in enumerate(x):
            src = held.OUT / t / f"case_{i:03}.json"
            prev = f.read(src)
            images = np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR) for a in rgb])
            assert prev["images"] == f.sha(images) and prev["plan"] == plan["parent"] and prev["i"] == i
            np.testing.assert_array_equal(u[i], prev["actions"])
            z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(images))[1]).float()
            rows.append(dict(i=i, episode=prev["episode"], original=file_digest(src), **order(z, models)))
        save_json(dest, dict(plan=lock, source=t, rows=rows))
        print(t, len(rows), flush=True)


if __name__ == "__main__":
    run()
