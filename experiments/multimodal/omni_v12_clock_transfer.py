"""Frozen direct prediction of the next four commands on held-out recordings.

The sole interventions are absence of context and replacing the requested
goal with one from another episode. Keep all scores offline. Evaluation
targets do not enter the proposal generator. Each dataset is read through
its existing independently hashed archive reader.
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_clock_direct as direct
from . import omni_v12_outcomes as held
from . import omni_v12_unseen as extra
from .omni_v12_cache import file_digest, save_json

f = held.f
policy = direct.policy
OUT = held.OUT.parent / "clock_transfer"
STARTS = [0, 4]
GAP = 6


def encode(net, ssl, x):
    return net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(x))[1]).float()


def extract(flow, z, other, previous):
    assert len(z) == 11 and len(other) == 2
    ix = torch.tensor(STARTS, device=z.device)
    current = z[ix].repeat(2, 1, 1)
    velocity = torch.stack([torch.zeros_like(z[0]), z[4] - z[3]]).repeat(2, 1, 1)
    target = torch.cat([z[ix + GAP], other], 0)
    d = previous.shape[-1]
    last = z.new_zeros(4, 4, 8)
    last[1::2, :, :d] = previous.clamp(-1, 1)
    mask = z.new_zeros(4, 8)
    mask[:, :d] = 1
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        bank = policy.library(flow, current, target, velocity, last, mask)
    features = policy.summary(current, target, velocity, bank, last)
    return dict(sense=features[:, :6].tolist(), commands=bank[:, :, :, :d].tolist())


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.15)
    f.seed(8435)
    net, ssl = held.get.load()
    path = OUT / "plan.json"
    OUT.mkdir(parents=True, exist_ok=True)
    fit = direct.training.OUT / "plan.json"
    spec = f.read(fit)
    assert spec["model"] == held.get.WEIGHT and spec["policy"] == file_digest(Path(policy.__file__))
    assert spec["code"] == file_digest(Path(direct.training.__file__))
    weights = {}
    for kind in spec["kinds"]:
        for s in spec["seeds"]:
            ck = direct.training.OUT / kind / f"seed_{s}.pt"
            info = f.read(ck.with_suffix(".json"))
            assert info["plan"] == file_digest(fit) and info["sha"] == file_digest(ck)
            weights[f"{kind}_{s}"] = info["sha"]
    groups = {}
    parents = {}
    for source in (held, extra):
        parent = source.OUT / "plan.json"
        old = f.read(parent)
        assert old["model"] == held.get.WEIGHT and old["code"] == file_digest(Path(source.__file__))
        assert source.input_plan() == old["registry"]
        parents[source.OUT.name] = file_digest(parent)
        for t, reg in old["registry"].items():
            if t not in groups:
                groups[t] = (source, reg)
    plan = dict(
        model=held.get.WEIGHT,
        code=file_digest(Path(__file__)),
        policy=spec["policy"],
        training=file_digest(fit),
        weights=weights,
        parents=parents,
        registry={k: v[0].OUT.name for k, v in groups.items()},
        starts=STARTS,
        gap=GAP,
        criterion="All 12 outcomes panels plus FourRoom and Ant. At t=0 with no history and t=4 with one real previous block, measure recorded next block clipped active-axis RMSE and cosine against zero, previous, h=6 flow and both choosers across three fits. Also repeat with goals replaced by the next recording cyclically. Paired episode bootstrap for RMSE change against direct and shuffled. Complete all panels before analysis. This is command reconstruction on the same evaluation cohorts, not control success.",
    )
    if path.exists():
        assert f.read(path) == plan
    else:
        save_json(path, plan)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for t, (source, reg) in groups.items():
        dest = OUT / (t + ".json")
        if dest.exists():
            assert f.read(dest)["plan"] == lock
            continue
        x, u = source.get_data(t, reg)
        assert len(x) == len(reg["ids"]) and u.shape[:3] == (len(x), 10, 4)
        assert 0 < u.shape[-1] <= 8 and np.isfinite(u).all()

        def read_case(i):
            src = source.OUT / t / f"case_{i:03}.json"
            prev = f.read(src)
            images = np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR) for a in x[i]])
            assert (
                prev["images"] == f.sha(images)
                and prev["plan"] == parents[source.OUT.name]
                and prev["i"] == i
            )
            assert prev["episode"] == reg["ids"][i] and prev["domain"] == t
            np.testing.assert_array_equal(u[i], prev["actions"])
            return encode(net, ssl, images), file_digest(src)

        rows = []
        first = read_case(0)
        here = first
        for i in range(len(x)):
            j = (i + 1) % len(x)
            assert reg["ids"][i] != reg["ids"][j]
            nxt = read_case(j) if j else first
            previous = torch.tensor(u[i, 3], device=here[0].device, dtype=torch.float)
            data = extract(net.flow, here[0], nxt[0][[6, 10]], previous)
            rows.append(dict(i=i, negative=j, original=here[1], **data))
            here = nxt
        save_json(dest, dict(plan=lock, source=t, rows=rows))
        print(t, len(rows), flush=True)


if __name__ == "__main__":
    run()
