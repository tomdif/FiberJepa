"""Match the reference's 16 simultaneous forecasts on the five past frames.
The first extraction split them into four smaller computations. The saved
queries remain untouched. Record that both computations are reproducible.
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_ordinal_plan as method
from . import omni_v12_outcomes as held
from .omni_v12_cache import file_digest, save_json

OUT = held.OUT.parent / "history_exact"
f = held.f


from torch.nn import functional as F

from . import omni_v12_patch_errors as extraction

CACHE = Path("scratch/v12_history_exact")


def estimate(net, current, u):
    n = len(u)
    d = u.size(-1)
    mask = current.new_zeros((n, 8))
    mask[:, :d] = 1
    start = current.expand(n, -1, -1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        a, b = net.world.step_twin(start, torch.zeros_like(start), F.pad(u, (0, 8 - d)), mask)
    return F.layer_norm(0.5 * (a.float() + b.float()), (start.shape[-1],))


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.15)
    f.seed(8435)
    net, ssl = held.get.load()
    prevplan = extraction.OUT / "plan.json"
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
        procedure=file_digest(Path(method.__file__)),
        patches=file_digest(prevplan),
        criterion="Match original batch sizes for all 16 history errors. Preserve and check the earlier archive from groups of four. Pre-existing future alternatives remain frozen. Require same historical mean errors as the original within 1e-5.",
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
        for i, rgb in enumerate(x):
            src = held.OUT / t / f"case_{i:03}.json"
            prev = f.read(src)
            images = np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR) for a in rgb])
            assert prev["images"] == f.sha(images) and prev["plan"] == plan["parent"] and prev["i"] == i
            np.testing.assert_array_equal(u[i], prev["actions"])
            z = net.vision_disreg.encode_patches(
                ssl.encode_rgb_world(torch.from_numpy(images[:5]))[1]
            ).float()
            cmd = torch.as_tensor(u[i, :4], device=z.device).float().clamp(-1.0, 1.0)
            prediction = estimate(net, z[:4].repeat_interleave(4, 0), cmd.repeat(4, 1, 1))
            first = (prediction - z[1:].repeat_interleave(4, 0)).square().mean(-1).reshape(4, 4, 256)
            torch.testing.assert_close(
                first.mean(-1).cpu(), torch.tensor(prev["trust"]["distances"]), rtol=1.0e-5, atol=1.0e-5
            )
            parts = torch.stack(
                [(estimate(net, z[j : j + 1], cmd) - z[j + 1]).square().mean(-1) for j in range(4)]
            )
            values.append([v.cpu().numpy() for v in [first, parts]])
            rows.append(dict(i=i, episode=prev["episode"], original=file_digest(src)))
        assert not bundle.exists()
        tmp = bundle.with_suffix(".part.npz")
        np.savez(tmp, **{k: np.stack(v) for k, v in zip(["earlier", "split"], zip(*values), strict=True)})
        tmp.rename(bundle)
        save_json(dest, dict(plan=lock, source=t, rows=rows, sha=file_digest(bundle)))
        print(t, len(rows), flush=True)


if __name__ == "__main__":
    run()
