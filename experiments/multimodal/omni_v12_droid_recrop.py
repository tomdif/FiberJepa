"""Path selection with the same synchronized DROID RGB pair.

Use small fixed variations of the crop and roll, using the same transform at
both endpoints. A predictive model checks motion proposals against the original
latent on the forward and reverse traversal. No test-time gradients or pose.
"""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_droid_response as response
from . import omni_v12_droid_stationary as stationary
from .omni_v12_droid_arc import SEEDS
from .omni_v12_droid_path_cache import OUT, digest, load

ROOT = OUT / "recrop"
CHANGES = [
    [1.0, 0.0, 0.0, 0.0],
    [1.0, 0.105, 0.0, 0.0],
    [1.0, -0.105, 0.0, 0.0],
    [0.86, 0.0, 0.125, 0.035],
    [0.86, 0.0, -0.125, 0.035],
    [0.86, 0.0, 0.0, -0.13],
    [0.86, 0.0, 0.0, 0.13],
    [1.12, 0.0, 0.0, 0.0],
]


def recrop(x):
    n, t, h, w, c = x.shape
    scale, a, u, v = x.new_tensor(CHANGES, dtype=torch.float32).T
    b = scale * a.cos()
    d = scale * a.sin()
    theta = torch.stack([b, -d, u, d, b, v], 1).reshape(-1, 2, 3)
    g = F.affine_grid(theta, (len(theta), t * c, h, w), align_corners=False)
    im = x.permute(0, 1, 4, 2, 3).reshape(n, t * c, h, w).float()
    view = F.grid_sample(
        im, g.reshape(1, -1, w, 2).expand(n, -1, -1, -1), align_corners=False, padding_mode="border"
    )
    items = view.reshape(n, t, c, len(theta), h, w).permute(0, 3, 1, 4, 5, 2)
    return torch.cat((x[:, None].float(), items[:, 1:]), 1)


def reverse(path):
    return (
        torch.cat([torch.zeros_like(path[..., :1, :]), path[..., :-1, :]], dim=-2).flip(-2)
        - path[..., -1:, :]
    )


def rank(net, poses, proposals):
    a, b = poses.unbind(1)
    k = proposals.shape[1]
    cmd = torch.stack([proposals, reverse(proposals)], dim=1)
    initial = poses[:, :, None].expand(-1, -1, k, -1)
    dz = stationary.change(net.forward_effect, initial.flatten(0, 2), cmd.flatten(0, 2)).reshape(
        *initial.shape
    )
    goal = torch.stack([b - a, a - b], 1)[:, :, None]
    values = [F.cosine_similarity(dz, t, dim=-1).mean(1) for t in (goal, goal.roll(1, 0))]
    return torch.stack(values, 1)


def candidates(net, x):
    n = len(x)
    variants = recrop(x)
    z = net.embed(variants.flatten(0, 1))
    _, p = net.estimate(z)
    _, rev = net.estimate(z.flip(1))
    bank = torch.cat([p.reshape(n, -1, 6, 7), reverse(rev).reshape(n, -1, 6, 7)], 1)
    score = rank(net, z.reshape(n, -1, 2, 256)[:, 0], bank)
    return (bank * net.scale)[..., :3], score


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    cfg = response.manifest()
    m = dict(
        source=digest(Path(__file__)),
        reference=digest(response.ROOT / "plan.json"),
        training=digest(stationary.RESULT / "plan.json"),
        changes=CHANGES,
        seeds=SEEDS,
        modes=["flow", "scramble"],
        temperature=0.045,
        primary="Development on the same left images as response. Soft selection versus average within 8 forward paths. Additional 8 reverse paths as secondary. Only the endpoints are used.",
    )
    response.exact(ROOT / "plan.json", m)
    x = response.panel(cfg["rows"])[0][:, 4:6].contiguous()
    for seed in SEEDS:
        for kind in m["modes"]:
            f = stationary.RESULT / kind / f"s{seed}_8500.pt"
            assert load(f.with_suffix(".json"))["weights"] == digest(f)
            path = ROOT / f"{kind}_{seed}.json"
            if path.exists():
                assert load(path)["plan"] == digest(ROOT / "plan.json")
                continue
            net = stationary.Anchored()
            net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)["state"])
            net.eval().cuda().to(memory_format=torch.channels_last)
            output = [candidates(net, b.cuda()) for b in x.split(64)]
            bank, values = [torch.cat(z).cpu().numpy() for z in zip(*output)]
            log = {}
            for k in [8, 16]:
                b = bank[:, :k]
                val = values[:, :, :k]
                w = np.exp((val - val.max(2, keepdims=True)) / m["temperature"])
                soft = w / w.sum(2, keepdims=True)
                for key, v in [
                    ("base", b[:, 0]),
                    ("avg", b.mean(1)),
                    ("score", np.einsum("nk,nktc->ntc", soft[:, 0], b)),
                    ("control", np.einsum("nk,nktc->ntc", soft[:, 1], b)),
                    ("hard", b[np.arange(len(b)), val[:, 0].argmax(1)]),
                ]:
                    log[key + str(k)] = v.tolist()
            response.exact(path, dict(plan=digest(ROOT / "plan.json"), weights=digest(f), curves=log))
            print(kind, seed, len(x), flush=True)


if __name__ == "__main__":
    run()
