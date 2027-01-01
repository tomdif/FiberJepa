"""Assess a single fused state with views excluded from the context.

All learned conditions use the same frozen encoder, set aggregation and
prediction weights. The hidden geometry is available only inside capture.
"""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_light_fusion as training
from . import omni_v12_shadow_scenes as scenes
from .omni_v12_cache import file_digest, save_json
from .omni_v12_light_fusion import base, enc, ray

OUT = training.OUT.parent / "light_predict"
S = 34478133
N = 48
KINDS = ["one", "clutter", "steps", "slope"]
ASK = [(k, t) for t in (10.0, 62.0) for k in range(4)]
MODES = [
    "one",
    "two",
    "repeat",
    "virtual",
    "eight",
    "wrong_pose",
    "wrong_scene",
    "no_cast",
    "mean",
    "nearest",
    "geometry",
    "zero",
]


def lights(i):
    first = [(i % 4, 42.0), ((i + 1) % 4, 42.0)]
    return first + [p for p in [(k, t) for t in (24.0, 42.0) for k in range(4)] if p not in first]


def capture(kind, i):
    seed = S + KINDS.index(kind) * 100 + i
    rng = np.random.default_rng(seed)
    if kind == "slope":
        y, x = np.mgrid[:64, :64]
        h = np.zeros_like(y, dtype=float)
        for j in range(5):
            u, v = rng.uniform(12.0, 52.0, size=2)
            w = rng.uniform(4.0, 11.0)
            h = np.maximum(h, np.clip(1 - np.hypot(y - u, x - v) / w, 0, 1) * rng.uniform(20, 64))
        a = rng.uniform(64.0, 216.0, (64, 64, 3))
    else:
        h, a = scenes.scene(rng, kind)
    c = lights(i)
    ref, rgb = ray.render(h / scenes.MM, a, c + ASK, seed + 10000, spread=1.0, noise=2.0)
    r, uncast = ray.render(h / scenes.MM, a, c, seed + 10000, cast=False, spread=1.0, noise=2.0)
    assert np.array_equal(r, ref)
    return ref, rgb[:8], rgb[8:], uncast


def extrapolate(ref, obs, known, query, seed):
    z = ray.infer(ref, obs, known, scenes.MM)
    return ray.render(z / scenes.MM, ref, query, seed, spread=1.0, noise=2.0)[1]


def make(kind, i):
    ref, ctx, y, empty = capture(kind, i)
    c = lights(i)
    v = extrapolate(ref, ctx[:2], c[:2], c[2:], seed=3002 + i)
    geo = extrapolate(ref, ctx, c, ASK, seed=5004 + i)
    return ref, ctx, y, empty, v, geo


def load(fit):
    folder = training.OUT / str(fit)
    p = folder / "plan.json"
    cfg = base.f.read(p)
    score = base.f.read(folder / "score.json")
    path = training.WEIGHTS / f"fusion_{fit}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert cfg["fit"] == fit and cfg["code"] == file_digest(Path(training.__file__))
    assert score["plan"] == ck["plan"] == file_digest(p) and file_digest(path) == score["sha"]
    assert all(
        file_digest(Path(__file__).with_name("omni_v12_" + k + ".py")) == v for k, v in cfg["modules"].items()
    )
    model, key, _ = base.load_net(fit)
    assert key == cfg["parent"]
    net = enc.Illuminate()
    net.load_state_dict(ck["state"])
    return (
        model.encoder.eval().cuda(),
        net.eval().to("cuda", memory_format=torch.channels_last),
        [key, score["sha"]],
    )


def evaluate(model, net, items, idx):
    b = len(items)
    ref, ctx, y, empty, v, geo = [torch.from_numpy(np.stack(arr)).cuda() for arr in zip(*items, strict=True)]
    directions = torch.stack([enc.directions(lights(i)) for i in idx]).cuda()
    ask = enc.directions(ASK).cuda().expand(b, -1, -1)
    regular = enc.features(model, ref, ctx)
    virtual = torch.cat([regular[:, :2], enc.features(model, ref, v)], 1)
    blank = enc.features(model, ref, empty)
    scores = []
    states = {}

    def forecast(features, light):
        z = net.fuse(features, light)
        pred = net.forecast(z.repeat_interleave(8, 0), ask.flatten(0, 1)).unflatten(0, (b, 8))
        return z, pred

    results = {}
    for name, f, l in [
        ("one", regular[:, :1], directions[:, :1]),
        ("two", regular[:, :2], directions[:, :2]),
        ("repeat", regular[:, :2].repeat(1, 4, 1, 1, 1), directions[:, :2].repeat(1, 4, 1)),
        ("virtual", virtual, directions),
        ("eight", regular, directions),
        ("wrong_pose", regular, directions.roll(2, 1)),
        ("wrong_scene", regular.roll(4, 0), directions),
        ("no_cast", blank, directions),
    ]:
        states[name], results[name] = forecast(f, l)
    torch.testing.assert_close(states["two"], states["repeat"], atol=5.0e-5, rtol=5.0e-5)
    flipped = net.fuse(regular.flip(1), directions.flip(1))
    check = (flipped - states["eight"]).abs().max()
    assert check < 0.0001
    results["mean"] = regular.mean(1, keepdim=True)
    nearest = (ask @ directions.transpose(1, 2)).argmax(2)
    results["nearest"] = regular[torch.arange(b, device=y.device)[:, None], nearest]
    results["geometry"] = enc.features(model, ref, geo)
    results["zero"] = 0.0
    # Compute held-out target features only after predictions.
    target = enc.features(model, ref, y)
    assert list(results) == MODES
    scores = torch.stack([(x - target).square().mean((2, 3, 4)) for x in results.values()], 1)
    assert torch.isfinite(scores).all()
    return scores.cpu().numpy(), float(check), base.f.sha(states["eight"].cpu().numpy())


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.12)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    models = {fit: load(fit) for fit in training.FITS}
    assert all(
        not set(lights(i)) & set(ASK) and not (set(lights(i)) | set(ASK)) & set(training.PROGRAM)
        for i in range(N)
    )
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "plan.json"
    assert not p.exists()
    cfg = dict(
        code=file_digest(Path(__file__)),
        source=file_digest(Path(scenes.__file__)),
        training=file_digest(Path(training.__file__)),
        seed=S,
        n=N,
        groups=KINDS,
        ask=ASK,
        context=[lights(i) for i in range(4)],
        modes=MODES,
        weights={str(s): m[2] for s, m in models.items()},
        block=8,
        protocol="Primary is squared error on the frozen feature response of eight new light settings, divided by error of predicting zero, pooled across held-out scenes by fit. Compare 8 observations to 2, and 2 plus 6 views generated only from those 2. Check exact same pair repeated, scrambled illumination metadata, paired spatial permutations across scenes, absent shadows, nearest direction, mean feature and a separate ray estimator. Test scenes, material draws and all commanded elevations are new. The controller never sees these measurements.",
    )
    save_json(p, cfg)
    tic = time.monotonic()
    for kind in KINDS:
        rows = []
        for lo in range(0, N, 8):
            ids = list(range(lo, lo + 8))
            data = [make(kind, i) for i in ids]
            results = []
            for s, (model, net, _) in models.items():
                scores, err, key = evaluate(model, net, data, ids)
                results.append(dict(fit=s, scores=scores.tolist(), error=err, state=key))
            rows.append(dict(lo=lo, checksums=[[base.f.sha(x) for x in a] for a in data], results=results))
            print(
                kind,
                lo,
                np.round(scores.mean((0, 2)) / scores[:, -1].mean(), 3),
                round(time.monotonic() - tic, 2),
                flush=True,
            )
        save_json(
            OUT / (kind + ".json"),
            dict(plan=file_digest(p), kind=kind, rows=rows, seconds=time.monotonic() - tic),
        )


if __name__ == "__main__":
    run()
