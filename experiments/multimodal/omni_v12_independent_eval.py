"""Paired comparison on unseen recordings, with forecasts from one common model.

The primary comparison repeats the already locked rule. A second rule is
specified before scoring. The only input to either rule is error on the
previous four transitions. Negating the option commands is a diagnostic
of whether learned predictions carry direction.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_independent as data
from .omni_v12_cache import file_digest, save_json

prior = data.prior
held = data.held
f = data.f
gate = prior.gate
OUT = data.OUT
SEED = 8647511


def history(models, z, u):
    assert len(z) == 5 and len(u) == 4
    d = u.shape[-1]
    mask = z.new_zeros(4, 8)
    mask[:, :d] = 1
    a = torch.nn.functional.pad(u, (0, 8 - d))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        state = {k: head(z[:4], torch.zeros_like(z[:4]), a, mask) for k, head in models.items()}
    return {k: (pred - z[1:]).square().mean((-2, -1)).tolist() for k, pred in state.items()}


def control(net, z, u, order):
    # Same six-way batches as the original evaluation.
    d = u.shape[-1]
    mask = z.new_zeros(6, 8)
    mask[:, :d] = 1
    y = []
    for now, ix in zip(z, order, strict=True):
        cur = now[None].expand(6, -1, -1)
        a = torch.nn.functional.pad(u[ix], (0, 8 - d))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p, q = net.world.step_twin(cur, torch.zeros_like(cur), a, mask)
        y.append(torch.nn.functional.layer_norm(0.5 * (p.float() + q.float()), (256,)))
    return torch.stack(y)


def measure(net, ssl, models, images, cmd, i):
    rng = np.random.default_rng(SEED + i)
    perm = np.stack([rng.permutation(6) for _ in range(6)])
    u = torch.tensor(cmd, device="cuda", dtype=torch.float).clamp(-1, 1)
    early = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(images[:5]))[1]).float()
    # All information for model selection is computed before future images.
    trust = gate.test.check(net, early, u[:4])
    errors = history(models, early, u[:4])
    chosen = gate.conservative(torch.tensor(trust["copy"]), torch.tensor(trust["distances"]))
    z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(images))[1]).float()
    order = torch.tensor(perm, device=z.device)
    baseline = control(net, z[4:10], u[4:], order)
    original = (baseline - z[5:, None]).square().mean((-2, -1))
    predictions = prior.measure(z, cmd, dict(trust=trust, order=perm.tolist(), selection=chosen), models)
    flip = prior.forecast(
        {k: v for k, v in models.items() if k.startswith("matched_")},
        z[4:10],
        z[4:10] - z[3:9],
        -u[4:],
        order,
    )
    opposite = {k: (v[0] - z[5:, None]).square().mean((-2, -1)).tolist() for k, v in flip.items()}
    return dict(
        trust=trust,
        history=errors,
        order=perm.tolist(),
        answers=perm.argsort(1).diagonal().copy().tolist(),
        base=original.tolist(),
        opposite=opposite,
        **predictions,
    )


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.19)
    f.seed(8435)
    net, ssl = held.get.load()
    models, weights = prior.load()
    parent = prior.OUT / "plan.json"
    old = f.read(parent)
    assert (
        old["weights"] == weights
        and old["code"] == file_digest(Path(prior.__file__))
        and old["model"] == held.get.WEIGHT
    )
    assert old["gate"] == file_digest(Path(gate.__file__)) and old["training"] == file_digest(
        prior.training.OUT / "plan.json"
    )
    registry = data.input_plan()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    plan = dict(
        parent=file_digest(parent),
        model=old["model"],
        code=file_digest(Path(__file__)),
        reader=file_digest(Path(data.__file__)),
        weights=weights,
        registry=registry,
        seed=SEED,
        criterion="Primary repeat of the matched seven-source learner with the unchanged historical rule on new recordings. Compare against v10 and copying, pooled by recording within each dataset, with separate per-view and per-fit results. Diagnostic alternative only when v10 total history error exceeds copy and the paired predictor has smaller total error and wins at least three of four historical transitions against v10. Test reversal of candidate controls. Forecasts omit previous velocity for all primary tests. Never pool across datasets. Do not assess before all nine panels finish.",
    )
    if path.exists():
        assert f.read(path) == plan
    else:
        save_json(path, plan)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for t, reg in registry.items():
        out = OUT / (t + ".json")
        if out.exists():
            assert f.read(out)["plan"] == lock
            continue
        tic = time.monotonic()
        x, u = data.get_data(t, reg)
        assert len(x) == len(reg["ids"]) and u.shape[:3] == (len(x), 10, 4) and np.isfinite(u).all()
        rows = []
        for i, rgb in enumerate(x):
            images = np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR) for a in rgb])
            row = measure(net, ssl, models, images, u[i], i)
            rows.append(dict(i=i, episode=reg["ids"][i], images=f.sha(images), actions=u[i].tolist(), **row))
        save_json(out, dict(plan=lock, source=t, rows=rows, seconds=time.monotonic() - tic))
        print(t, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
