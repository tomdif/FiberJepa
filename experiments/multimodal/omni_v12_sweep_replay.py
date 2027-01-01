"""Measure drift of frozen nine-source controls on 25 panels under changing lighting."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_day_color as perturb
from . import omni_v12_sweep_fit as learn
from . import omni_v12_way_panel as prev
from .omni_v12_cache import file_digest, save_json
from .omni_v12_sweep_fit import anch, model, old
from .omni_v12_way_panel import encode, seq

OUT = learn.OUT.parent / "sweep_verified"
MODES = ["raw", "field", "paired", "sweep"]
LIGHT = ["clean", "moving", "cast", "both", "pool"]


def load(fit):
    net, key, _ = old.load_net(fit)
    heads = {}
    weights = [key]
    draws = []
    for mode in model.MODES:
        dest = learn.OUT / str(fit) / mode
        spec = old.f.read(dest / "plan.json")
        report = old.f.read(dest / "score.json")
        path = learn.WEIGHTS / f"{mode}_{fit}.pt"
        assert spec["parent"] == key and spec["code"] == file_digest(Path(learn.__file__))
        assert spec["mode"] == mode and spec["fit"] == fit and report["sha"] == file_digest(path)
        assert all(
            file_digest(Path(__file__).with_name("omni_v12_" + k + ".py")) == v
            for k, v in spec["modules"].items()
        )
        ck = torch.load(path, weights_only=True, map_location="cpu")
        assert report["plan"] == ck["plan"] == file_digest(dest / "plan.json")
        n = model.Restore()
        n.load_state_dict(ck["state"])
        heads[mode] = n.eval()
        weights.append(report["sha"])
        draws.append(report["draw"])
    assert draws[0] == draws[1]
    return net, heads, weights


def change(x, g, i, k):
    if k == "both":
        return perturb.disturb(x, "moving", i + 44303, 16), perturb.disturb(g, "moving", i + 44303, 40)
    if k == "pool":
        rng = np.random.default_rng(i + 423523)
        y, u = np.mgrid[-1:1:112j, -1:1:112j]
        d = np.hypot(
            (u - rng.uniform(-0.5, 0.5)) / rng.uniform(0.4, 0.9),
            (y - rng.uniform(-0.5, 0.5)) / rng.uniform(0.4, 0.9),
        )
        gain = 0.36 + 0.68 * np.clip((d - 0.82) * 3.8, 0, 1)
        return np.rint(x * gain[..., None]).clip(0, 255).astype(np.uint8), g
    return perturb.disturb(x, k, i + 44303, 16), g


def measure(net, heads, raw, fixed, goal, active, hist, mask):
    code = model.encode(net.encoder, raw, fixed)
    assert torch.equal(raw[~active], fixed[~active])
    error = (code[~active, 0] - code[~active, 1]).abs()
    dev = 0.0 if not error.numel() else float(error.max())
    assert dev < 0.0001, dev
    # Use the original representation identically on inactive rows.
    code[~active, 1] = code[~active, 0]
    goal_code = net.encoder(goal)
    zs = torch.stack([code[:, 0], code[:, 1], *[heads[k](code, active, k) for k in model.MODES]], 1)
    assert torch.equal(zs[~active], zs[~active, :1].expand(-1, 4, -1))
    action = torch.stack([net.commands(z.contiguous(), goal_code, hist) * mask for z in zs.unbind(1)], 1)
    assert torch.equal(action[~active], action[~active, :1].expand_as(action[~active]))
    assert torch.isfinite(action).all()
    return dict(dev=dev, items=[encode(y) for y in [code[:, 0], code[active, 1:], goal_code, action]])


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.11)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    nets = {}
    weights = {}
    for s in learn.FITS:
        net, heads, h = load(s)
        nets[s] = (net.cuda(), {k: v.cuda() for k, v in heads.items()})
        weights[str(s)] = h
    p = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    assert not p.exists()
    groups = seq.files()
    save_json(
        p,
        dict(
            code=file_digest(Path(__file__)),
            train=file_digest(Path(learn.__file__)),
            shift=file_digest(Path(perturb.__file__)),
            source=file_digest(Path(prev.__file__)),
            cases=file_digest(prev.OUT / "plan.json"),
            models=weights,
            groups=list(groups),
            lighting=LIGHT,
            kinds=MODES,
            protocol="Primary is the change in command deviation from the clean teacher under a moving band of light. Measure also actual recorded action error, current-code drift and behavior on unmodified frames. All panels use one shared model per fit, one common photometric gate and the same calibration. Compare sweep against paired under equal update count, then against field. The exposure operation is a change in intensity, with no access to geometry. Each captured view is an offline replay and does not measure task success.",
        ),
    )
    lock = file_digest(p)
    for name, info in groups.items():
        x, u, ids, hashes = seq.get(*info)
        n = len(ids)
        path = prev.OUT / (name + ".json")
        prior = old.f.read(path)
        raw = torch.tensor(u, device="cuda").float().flatten(1, 2)
        assert prior["ids"] == ids and prior["n"] == n and encode(raw[:, 11:20]) == prior["raw"]
        d = raw.shape[-1]
        hist = F.pad(raw[:, 11:16].clamp(-1.0, 1.0), (0, 8 - d))
        mask = raw.new_zeros(n, 1, 8)
        mask[:, :, :d] = 1
        rgb = np.stack(
            [[cv2.resize(a, (112, 112), interpolation=cv2.INTER_AREA) for a in row[[4, 5, 10]]] for row in x]
        )
        assert old.f.sha(rgb) == prior["pixels"]
        outputs = {}
        for k in LIGHT:
            images, targets = map(
                np.stack, zip(*(change(row[0], row[2], i, k) for i, row in enumerate(rgb)), strict=True)
            )
            correct, log = zip(
                *(anch.anchor(a, b) for a, b in zip(images, targets, strict=True)), strict=True
            )
            active = np.array([v["used"] for v in log])
            fixed = np.stack(correct)
            assert np.array_equal(images[~active], fixed[~active])
            args = [torch.from_numpy(m).cuda() for m in (images, fixed, targets, active)]
            values = [measure(net, heads, *args, hist, mask) for net, heads in nets.values()]
            outputs[k] = dict(
                active=active.tolist(),
                tag=[a["mode"] for a in log],
                pixels=[old.f.sha(m) for m in (images, fixed, targets)],
                values=values,
            )
        save_json(
            OUT / (name + ".json"), dict(plan=lock, name=name, n=n, prior=file_digest(path), outputs=outputs)
        )
        print(name, n, [sum(v["active"]) for v in outputs.values()], flush=True)


if __name__ == "__main__":
    run()
