"""Undo mixing across time using an independently encoded pair of views.

Build a motion estimate (odd under swapping views) and a cross-context
correction (even). Fit two shared scalars in the tangent plane of the full
clip embedding, with and without the frozen shared motion predictor.
"""

from pathlib import Path

import numpy as np
import torch

from fiberjepa import omni_v6

from . import omni_v12_forecast as forecast
from . import omni_v12_foundation_eval as f
from . import omni_v12_halves as halves
from . import omni_v12_slope as slope
from .omni_v12_cache import file_digest, save_json

ROOT = halves.ROOT.parent / "boundary"


def read_model():
    src = slope.WEIGHTS / "kinetic.pt"
    assert file_digest(src) == f.read(slope.ROOT / "plan.json")["models"]["kinetic"]["sha"]
    return torch.load(src, weights_only=True, map_location="cuda")


def views(k, part):
    rec = f.read(halves.ROOT / (k + ".json"))
    path = halves.FOLDER / (k + ".npz")
    assert file_digest(path) == rec["sha"]
    with np.load(path, allow_pickle=False) as a:
        assert str(a["plan"]) == rec["plan"] == file_digest(halves.ROOT / "plan.json")
        n = rec["first"]
        x = a["z"]
    if part == "train":
        assert n == 0
    return torch.from_numpy(x[:n] if part == "old" else x[n:]).cuda()


def geometry(z, clips):
    left, right = clips.unbind(1)
    direction = slope.tangent(z, right - left)
    boundary = slope.tangent(z, 0.5 * (right + left) - z)
    return torch.stack([direction, boundary], -1)


def step(x, fit):
    return slope.tangent(x["latent"], slope.design(x, fit["stats"]) @ fit["weight"])


def train(net, fit):
    data = []
    for k in forecast.SOURCES:
        x = slope.get(net, k)
        z = x["latent"]
        phi = geometry(z, views(k, "train"))
        y = slope.tangent(z, x["target"] - z)
        data.append((phi, y, step(x, fit)))
    a, y, u = [torch.cat(v) for v in zip(*data, strict=True)]
    # Kinetic is frozen. No coefficient multiplies a training target at inference.
    return dict(
        both=forecast.fit(a, y - u),
        views=forecast.fit(a, y),
        rate=forecast.fit(a[:, :, :1], y),
        mix=forecast.fit(a[:, :, 1:], y),
    )


def predict(x, fit, v, c):
    z = x["latent"]
    a = geometry(z, v)
    u = step(x, fit)
    correct = a @ c["both"]
    missing = step(dict(x, commands=x["commands"] * 0), fit)
    swapped = step(dict(x, commands=x["commands"].roll(len(z) // 2, 0)), fit)
    second = geometry(z, v.flip(1)) @ c["both"]
    result = dict(
        kinetic=u,
        both=u + correct,
        views=a @ c["views"],
        rate=a[:, :, :1] @ c["rate"],
        mix=a[:, :, 1:] @ c["mix"],
        reverse=u + second,
        zero=missing + correct,
        swapped=swapped + correct,
    )
    return dict(hold=z, **{k: forecast.norm(z + w) for k, w in result.items()})


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    f.seed(74481)
    net = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=False).model.omni6.video.eval()
    fit = read_model()
    weights = train(net, fit)
    ROOT.mkdir(exist_ok=True, parents=True)
    spec = dict(
        code=file_digest(Path(__file__)),
        parent=f.WEIGHT,
        kinetic=file_digest(slope.ROOT / "plan.json"),
        halves=file_digest(halves.ROOT / "plan.json"),
        training={k: file_digest(halves.ROOT / (k + ".json")) for k in forecast.SOURCES},
        weights={k: v.tolist() for k, v in weights.items()},
        primary="both",
        definition="12,288 clips for two global coefficients. Inputs are identical to kinetic. Same frozen weights with extra encoder calls on the two half clips. Evaluate old windows and separate windows as development.",
    )
    path = ROOT / "plan.json"
    if path.exists():
        assert f.read(path) == spec
    else:
        save_json(path, spec)
    print(spec["weights"], flush=True)
    for part in ["old", "separate"]:
        for k in slope.media.VI:
            fn = part + "_" + k + ".json"
            if (ROOT / fn).exists():
                assert f.read(ROOT / fn)["plan"] == file_digest(path)
                continue
            x = slope.get(net, k, part == "separate")
            y = x.pop("target")
            guesses = predict(x, fit, views(k, part), weights)
            scores = {key: (value - y).square().mean(1).tolist() for key, value in guesses.items()}
            save_json(
                ROOT / fn,
                dict(
                    plan=file_digest(path),
                    input=file_digest(halves.ROOT / (k + ".json")),
                    previous=file_digest(slope.ROOT / fn),
                    values=scores,
                ),
            )
            print(
                part,
                k,
                {
                    key: round(float(100 * (1 - np.mean(v) / np.mean(scores["hold"]))), 3)
                    for key, v in scores.items()
                },
                flush=True,
            )


if __name__ == "__main__":
    run()
