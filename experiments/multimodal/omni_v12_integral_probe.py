"""Compare motion retrieval with the scale of the actions actually issued.
Diagnostic on training replay, not a held-out evaluation. Only the first
fit. No environment state and no use of reserve images.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_integral as s
from . import omni_v12_shared_rgb as common
from .omni_v12_cache import file_digest, save_json
from .omni_v12_integral_eval import get_model


def response(z, after):
    return F.normalize(after, dim=-1) - F.normalize(z, dim=-1)


def stats(u, y):
    a = u.sum(1)
    b = y.sum(1)
    return dict(
        mag=u.abs().mean(1).mean(1),
        dist=a.norm(dim=1),
        alignment=F.cosine_similarity(a, b),
        err=(a - b).norm(dim=1),
        speed=u.norm(dim=-1).mean(dim=-1),
    )


def probe(net, rep, rng, task):
    fn, cache, layout = rep
    x, p, u, _ = fn(cache, rng, net, 128, "cpu", 30, 0.45, 0.0, layout)
    a, b, g = net.encoder(x.flatten(0, 1).cuda()).reshape(len(x), 3, -1).unbind(1)
    d = u.size(-1)
    p = common.pad(p.cuda())
    u = common.pad(u.cuda())
    near = net.commands(a, b, p)
    real = net.commands(a, g, p)
    idle = net.commands(a, a, p)
    bank = common.candidates(u, len(x))
    target = response(a, b)
    estimates = torch.stack([response(a, net.next_state(a, v, p)) for v in bank.unbind(1)], 1)
    test = F.cosine_similarity(estimates, target[:, None], dim=-1)
    extra = {
        k: stats(v[:, :, :d], u[:, :, :d])
        for k, v in dict(actual=u, zero=u * 0.0, near=near, distant=real, same=idle).items()
    }
    flat = {k + "_" + m: w for k, vals in extra.items() for m, w in vals.items()}
    flat.update(
        match=(test.argmax(1) == 0).float(),
        true_cos=test[:, 0],
        false_cos=test[:, 1:].mean(1),
        true_dist=target.norm(dim=-1),
        predicted_dist=estimates[:, 0].norm(dim=-1),
        history=p.abs().sum((1, 2)),
    )
    return {k: v.cpu().numpy() for k, v in flat.items()}


@torch.inference_mode()
def run(mode, steps):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.045)
    seed = 3072
    net, cert = get_model(seed, mode, steps)
    net.cuda()
    results = {}
    for task in s.TASKS:
        rep = s.data(task)
        rng = np.random.default_rng(1922382)
        samples = [probe(net, rep, rng, task) for _ in range(16)]
        z = {k: np.concatenate([x[k] for x in samples]) for k in samples[0]}
        assert all(np.isfinite(v).all() and len(v) == 2048 for v in z.values())
        results[task] = {
            g: {k: float(v[mask].mean()) for k, v in z.items()}
            for g, mask in [
                ("all", z["history"] >= 0.0),
                ("empty", z["history"] == 0.0),
                ("present", z["history"] > 0.0),
            ]
        }
        r = results[task]["empty"]
        print(
            task,
            [
                (k, round(r[k], 3))
                for k in [
                    "actual_dist",
                    "near_dist",
                    "distant_dist",
                    "same_dist",
                    "match",
                    "true_cos",
                    "near_alignment",
                    "distant_alignment",
                ]
            ],
        )
        del rep
    dst = s.ROOT / f"{mode}_{seed}/response_{steps}.json"
    assert not dst.exists()
    save_json(dst, dict(source=file_digest(Path(__file__)), weights=cert, n=2048, results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=s.MODES, required=True)
    p.add_argument("--steps", type=int, default=9600)
    run(**vars(p.parse_args()))
