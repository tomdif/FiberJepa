"""Two synchronized DROID cameras. Score motion hypotheses in both views.

Each view first predicts a motion. A convex mixture of the two commands is
the proposed physical path. Check the proposed path in both latent cameras
using the existing forward predictor and the reverse traversal. Compare with
equal weighting, one view, and mismatched latent targets. This is an offline
reconstruction test. Never use actual trajectory values during selection.
"""

import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_droid_response as response
from . import omni_v12_droid_stationary as stationary
from .omni_v12_droid_arc import SEEDS, read_video
from .omni_v12_droid_path_cache import OUT, digest, load

ROOT = OUT / "directions"


def mix(path, alpha):
    return path[:, 0, None] * alpha.reshape(1, -1, 1, 1) + path[:, 1, None] * (1 - alpha.reshape(1, -1, 1, 1))


def evidence(net, z, candidates):
    n, h = candidates.shape[:2]
    # Compare two views in both directions with one path. Reversing the
    # second view alone would not be a physically possible explanation.
    rev = (
        torch.cat([torch.zeros_like(candidates[:, :, :1]), candidates[:, :, :-1]], 2).flip(2)
        - candidates[:, :, -1:]
    )
    commands = torch.stack((candidates, rev), 2)[:, :, :, None].expand(-1, -1, -1, 2, -1, -1)
    a = z.transpose(1, 2)
    move = a.flip(1) - a
    initial = a[:, None].expand(-1, h, -1, -1, -1).reshape(-1, a.size(-1))
    dz = stationary.change(net.forward_effect, initial, commands.flatten(0, 3))
    proposed = dz.reshape(n, h, 2, 2, -1)
    return torch.stack(
        [
            F.cosine_similarity(proposed, target[:, None], dim=-1).mean((2, 3))
            for target in [move, move.roll(1, 0)]
        ],
        1,
    )


def mesh(like):
    u = torch.linspace(0.0, 1.0, 5, device=like.device)
    cart = torch.cartesian_prod(u, u, u)
    # The same number of alternatives to control for the inference budget.
    scalar = torch.linspace(0.0, 1.0, len(cart), device=like.device)[:, None].expand(-1, 3)
    return torch.cat([scalar, cart], 0)


def proposals(paths, axes):
    # Rotate and grip with the average mixing coefficient. Let Cartesian
    # components select different viewpoints while retaining time coherence.
    k = axes.mean(1, keepdim=True).expand(-1, 4)
    w = torch.cat([axes, k], 1)[None, :, None]
    return paths[:, 0, None] * w + paths[:, 1, None] * (1.0 - w)


def solve(net, x, mode):
    z = net.embed(x.flatten(0, 1))
    _, p = net.estimate(z)
    paths = p.reshape(len(x), 2, 6, 7)
    z = z.reshape(len(x), 2, 2, -1)
    scores = evidence(net, z, proposals(paths, mesh(paths)))
    return paths * net.scale, scores


def lock():
    manifest = response.manifest()
    source = response.ROOT / "plan.json"
    goal = response.ROOT / "observations.json"
    assert load(goal)["plan"] == digest(source)
    cfg = dict(
        source=digest(Path(__file__)),
        reference=digest(source),
        results=digest(goal),
        training=digest(stationary.RESULT / "plan.json"),
        rows=len(manifest["rows"]),
        seeds=SEEDS,
        networks=["flow", "scramble"],
        grid=125,
        primary="3D product grid of camera mixing weights versus equal budget of 125 scalar weights. Score via the frozen Flow model and posterior average at .045. Prior five sites with equal weight. Report the same controls with wrong targets and shuffled training.",
    )
    response.exact(ROOT / "plan.json", cfg)
    return cfg, manifest


def panel(rows):
    x = []
    for r in rows:
        views = []
        for camera in [0, 1]:
            imgs, _ = read_video((r["shard"], r["group"], r["id"], camera, r["k"]))
            assert len(imgs) == r["k"]
            views.append(imgs[r["indices"][4:]])
        x.append(views)
    return torch.from_numpy(np.array(x))


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    cfg, manifest = lock()
    x = panel(manifest["rows"])
    for seed in SEEDS:
        for k in cfg["networks"]:
            f = stationary.RESULT / k / f"s{seed}_8500.pt"
            proof = load(f.with_suffix(".json"))
            assert digest(f) == proof["weights"] and seed == proof["seed"]
            out = ROOT / f"{k}_{seed}.json"
            if out.exists():
                assert load(out)["plan"] == digest(ROOT / "plan.json")
                continue
            m = stationary.Anchored()
            m.load_state_dict(torch.load(f, weights_only=True, map_location="cpu")["state"])
            m.eval().cuda().to(memory_format=torch.channels_last)
            tic = time.monotonic()
            paths, scores = [
                torch.cat(u).cpu().numpy() for u in zip(*(solve(m, t.cuda(), k) for t in x.split(32)))
            ]
            dt = time.monotonic() - tic
            assert (
                paths.shape == (len(x), 2, 6, 7)
                and scores.shape == (len(x), 2, 250)
                and np.isfinite(paths).all()
                and np.isfinite(scores).all()
            )
            response.exact(
                out,
                dict(
                    weights=proof["weights"],
                    plan=digest(ROOT / "plan.json"),
                    curves=paths[:, :, :, :3].tolist(),
                    scores=scores.tolist(),
                    mode=k,
                    seed=seed,
                    seconds=dt,
                ),
            )
            print(seed, k, len(x), dt, flush=True)


if __name__ == "__main__":
    run()
