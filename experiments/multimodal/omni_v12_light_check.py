"""Blind evaluation of residual fusion on independently generated test scenes."""

from pathlib import Path

import numpy as np
import torch

from . import omni_v12_light_evidence as exp
from .omni_v12_cache import file_digest, save_json
from .omni_v12_light_evidence import base, enc, probe

OUT = exp.OUT.parent / "light_check"
N = 48
START = 1200
MODES = [
    "two",
    "joint",
    "two_only",
    "separated",
    "swap",
    "blank",
    "eight",
    "geometry_two",
    "geometry_eight",
    "zero",
]


def load(fit):
    model, parent, keys = probe.load(fit)
    heads = {}
    checks = []
    for m in exp.MODES:
        file = exp.WEIGHTS / f"{m}_{fit}.pt"
        ck = torch.load(file, map_location="cpu", weights_only=True)
        spec = exp.OUT / str(fit) / m / "plan.json"
        s = base.f.read(spec)
        c = base.f.read(spec.with_name("score.json"))
        assert (
            s["code"] == file_digest(Path(exp.__file__))
            and s["parent"] == keys
            and s["fit"] == fit
            and s["mode"] == m
        )
        assert c["plan"] == ck["plan"] == file_digest(spec) and c["sha"] == file_digest(file)
        update = exp.Update()
        update.load_state_dict(ck["state"])
        heads[m] = update.eval().to("cuda", memory_format=torch.channels_last)
        checks.append(c["draw"])
        keys = keys[:2]
    assert checks[0] == checks[1]
    return model, parent, heads, keys + [file_digest(exp.WEIGHTS / f"{m}_{fit}.pt") for m in exp.MODES]


def make(kind, i):
    r, x, y, n, v, g = probe.make(kind, i)
    two = probe.extrapolate(r, x[:2], probe.lights(i)[:2], probe.ASK, seed=i + 10972)
    return r, x, y, v, g, two


def evaluate(model, net, heads, items, ids):
    r, x, y, v, g, two = [torch.from_numpy(np.stack(m)).cuda() for m in zip(*items, strict=True)]
    dirs = torch.stack([enc.directions(probe.lights(i)) for i in ids]).cuda()
    query = enc.directions(probe.ASK).cuda().expand(len(r), -1, -1)
    obs = enc.features(model, r, x)
    extra = enc.features(model, r, v)
    a = net.fuse(obs[:, :2], dirs[:, :2])
    b = net.fuse(extra, dirs[:, 2:])
    mixed = net.fuse(torch.cat((obs[:, :2], extra), 1), dirs)
    grids = [
        a,
        mixed,
        heads["two_only"](a, a),
        heads["separated"](a, b),
        heads["separated"](a, b.roll(4, 0)),
        heads["separated"](a, torch.zeros_like(b)),
        net.fuse(obs, dirs),
    ]
    results = [
        net.forecast(z.repeat_interleave(8, 0), query.flatten(0, 1)).unflatten(0, (len(r), 8)) for z in grids
    ]
    results.extend([enc.features(model, r, two), enc.features(model, r, g), 0.0])
    target = enc.features(model, r, y)
    scores = torch.stack([(z - target).square().mean((2, 3, 4)) for z in results], 1)
    assert torch.isfinite(scores).all() and scores.shape == (len(items), len(MODES), 8)
    return scores.cpu().tolist()


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.12)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    models = {s: load(s) for s in exp.training.FITS}
    OUT.mkdir(exist_ok=True, parents=True)
    p = OUT / "plan.json"
    assert not p.exists()
    save_json(
        p,
        dict(
            code=file_digest(Path(__file__)),
            training=file_digest(Path(exp.__file__)),
            source=file_digest(Path(probe.__file__)),
            start=START,
            n=N,
            groups=probe.KINDS,
            modes=MODES,
            weights={str(s): model[-1] for s, model in models.items()},
            protocol="Primary comparison is the two matched residual modules. Both predict eight withheld latent responses. Only one has access to the representation of six views generated from the two observations. Compare with mixing the inferred views directly, swapping the inferred evidence between scenes, a zero auxiliary grid, eight observations and calibrated geometry prediction from two and eight views. Scenes are freshly sampled. All conditions include an overhead reference.",
        ),
    )
    for name in probe.KINDS:
        rows = []
        for j in range(START, START + N, 8):
            ids = list(range(j, j + 8))
            data = [make(name, i) for i in ids]
            output = [evaluate(*model[:3], data, ids) for model in models.values()]
            rows.append(dict(start=j, checksums=[[base.f.sha(x) for x in a] for a in data], scores=output))
        u = np.asarray([row["scores"] for row in rows]).mean((0, 2, 4))
        print(name, np.round((u / u[:, -1:]).mean(0), 4), flush=True)
        save_json(OUT / (name + ".json"), dict(plan=file_digest(p), name=name, rows=rows))


if __name__ == "__main__":
    run()
