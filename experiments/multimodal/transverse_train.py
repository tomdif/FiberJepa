"""Keep a learned semantic correction away from directions of frequent physical variation."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fiberjepa import tangent as op

from . import integral_fit as raw
from . import potential_train as ref
from .download import digest
from .robot_data import ensure

data = raw.data
ROOT = raw.ROOT.parent / "transverse"
MODELS = data.MODELS / "transverse"
MODES = ("full", "plain", "change", "shuffled", "direct", "no_base")
WIDTH = 768
HIDDEN = 32
RIDGE = 1.0e-5


def settings(name, mode):
    ensure(mode in MODES, "Unknown configuration")
    return dict(
        parent=name,
        condition=mode,
        seed=ref.setting(name, "linked")["seed"],
        steps=ref.STEPS,
        peak=ref.PEAK,
        batch=ref.BATCH,
        width=WIDTH,
        hidden=HIDDEN,
        ridge=RIDGE,
        base=digest(raw.MODELS / (name + "_raw.npz")),
        code=digest(__file__),
        op=digest(op.__file__),
        recipe=digest(ref.__file__),
        raw=digest(raw.__file__),
    )


def load(name, mode):
    d = torch.load(MODELS / (name + "_" + mode + ".pt"), map_location="cpu", weights_only=True)
    ensure(d["spec"] == settings(name, mode), "Bad transverse fit")
    net = op.Transverse(WIDTH, HIDDEN)
    net.load_state_dict(d["model"])
    return net.eval()


def projection(d, mode):
    # Differences cancel the intercept. Absolute examples also protect
    # the visual origin and the command-to-physical-coordinate calibration.
    z = d["rgb"]
    a = z[d["links"][0]]
    b = z[d["links"][1]]
    delta = torch.cat([b - a, torch.zeros_like(a[:, :1])], 1)
    basis = [delta, op.homogeneous(d["action"]), op.homogeneous(d["extra"])]
    if mode != "change":
        basis.append(op.homogeneous(z))
    if mode == "plain":
        return torch.eye(WIDTH + 1, device=z.device)
    filt = op.attenuator(torch.cat(basis), RIDGE)
    if mode == "shuffled":
        order = torch.randperm(WIDTH + 1, generator=torch.Generator().manual_seed(613282)).to(
            z.device
        )
        filt = filt[order][:, order]
    return filt


def features(d, r, mode):
    p = projection(d, mode)
    x = d.copy()
    scales = {}
    for k in raw.KINDS:
        z = op.homogeneous(d[k])
        u = z @ p
        x[k] = torch.cat([d[k], r[k], u], -1)
        scales[k] = float(u.norm() / z.norm())
    return x, p, scales


def run(name, mode, d, info, r, device):
    spec = settings(name, mode)
    stem = name + "_" + mode
    path = MODELS / (stem + ".pt")
    ensure(not path.exists(), "Already fitted")
    data.precise(device, spec["seed"])
    net = op.Transverse(WIDTH, HIDDEN).to(device)
    if mode != "no_base":
        w = raw.load(name, "raw")
        ensure(torch.count_nonzero(w[:WIDTH]) == 0, "Unexpected semantic inputs")
        net.base.copy_(w[WIDTH:])
    x, p, scales = features(d, r, mode)
    g = torch.Generator(device=device).manual_seed(spec["seed"] + 1)
    pool = torch.arange(len(d["audio"]), device=device)
    axes = torch.tensor(ref.speech_world.AXES, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=ref.PEAK, weight_decay=0.01)
    trace = []
    chunk = []

    def predict(x):
        v, z = x.split((WIDTH + 9, WIDTH + 1), -1)
        return net(v, z)

    for i in range(ref.STEPS):
        lr = ref.train.schedule(i, ref.STEPS, ref.PEAK)
        for group in opt.param_groups:
            group["lr"] = lr
        b = ref.batch(x, pool, g)
        opt.zero_grad(set_to_none=True)
        value, components = ref.loss(predict, b, axes, "direct" if mode == "direct" else "linked")
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        chunk.append(torch.cat([value.detach().view(1), components, norm.view(1)]))
        if (i + 1) % 256 == 0:
            v = torch.stack(chunk).double()
            ensure(bool(torch.isfinite(v).all()), "Training divergence")
            trace.append(
                dict(step=i + 1, rate=lr, mean=v.mean(0).tolist(), peak=float(v[:, -1].max()))
            )
            chunk.clear()
            if (i + 1) % 2048 == 0:
                print(stem, i + 1, np.round(trace[-1]["mean"], 4), flush=True)
    with torch.no_grad():
        expected = predict(b[0])
        net.fold(p)
        got = net(b[0][:, : WIDTH + 9])
        error = float(abs(expected - got).max())
        ensure(error < 1.0e-4, "Projection fusion failed")
    ref.train.store(path, dict(model=net.state_dict(), spec=spec))
    meta = dict(
        spec=spec,
        cache=info,
        model=digest(path),
        parameters=sum(v.numel() for v in net.parameters()),
        fixed=net.base.numel(),
        n_voice=len(pool),
        scales=scales,
        fold_error=error,
        terms=["overall", "motion", "transition", "writing", "voice", "additional", "grad_norm"],
        trace=trace,
    )
    log = ROOT / "train" / (stem + ".json")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(meta, indent=2) + "\n")
    print(stem, meta["model"], np.round(list(scales.values()), 4), error, flush=True)


def train(name, modes, device):
    data.precise(device)
    imgs, links, c, _ = data.motion_data()
    voice, labels, _, _ = data.word_data(device)
    words = data.encode_text(data.WORDS, device=device)
    bank = dict(rgb=imgs, action=c, text=words, audio=voice, extra=data.extra())
    r = {k: raw.measure(k, v, device) for k, v in bank.items()}
    d, info = raw.moment_data.read(name, "spatial", device)
    np.testing.assert_array_equal(d["spoken"].cpu(), labels)
    np.testing.assert_array_equal(d["links"].cpu(), links)
    for mode in modes:
        run(name, mode, d, info, r, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=data.NAMES)
    p.add_argument("modes", nargs="+", choices=MODES)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    train(a.name, a.modes, torch.device(a.device))
