"""Measure what different goals imply about a bank of imagined movements.

Exploration on the previously scored 128 open-room starts. Each goal enters as
one query vector. After encoding the vector there is no sensor argument.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint
from fiberjepa import consequences as op

from . import compass
from . import radial_eval as prev
from .download import digest
from .robot_data import ensure, store
from .train import setup

fit = prev.fit
world = prev.world
ROOT = world.ROOT.parent / "consequences"
DELAY = 8
COUNT = 8
RADIUS = 0.75
OFFSET = np.pi / 32
FEATURES = ("goal", "action", "state", "action_code", "state_code", "action_hidden", "state_hidden")
BASE = ("inverse", "physical", "forward", "command")
METHODS = (*BASE, *FEATURES, *("zero_" + s for s in FEATURES))
PARTS = prev.SENSORS


def response(net, scene, current, cue, scale):
    """Read the same seven features in the same order for every query."""
    hidden = []

    def capture(_module, _inputs, x):
        hidden.append(x)

    hook = net.finish.register_forward_hook(capture)
    try:
        forecast = net.predict(scene, [("action", DELAY), ("state", DELAY)], cue=cue)
    finally:
        hook.remove()
    ensure(len(hidden) == 1, "Ambiguous readout")
    values = forecast.values[:, :, :2]
    return dict(
        goal=cue,
        action=values[:, 0],
        state=(values[:, 1] - current) * scale,
        action_code=forecast.latent[:, 0],
        state_code=forecast.latent[:, 1],
        action_hidden=hidden[0][:, 0],
        state_hidden=hidden[0][:, 1],
    )


def describe(net, scene, current, query, scale):
    n, k, _ = query.shape
    responses = response(
        net,
        fit.earlier.hf.repeat(scene, k),
        current.repeat_interleave(k, 0),
        query.flatten(0, 1),
        scale,
    )
    return {key: v.reshape(n, k, -1) for key, v in responses.items()}


def prepare(net, scene, current, neutral, scale):
    a = op.ring(COUNT, radius=RADIUS, offset=OFFSET, device=current.device)
    program = a[:, None, :].expand(-1, DELAY, -1)
    image = net.candidates(
        scene, [("rgb", DELAY)], program.expand(len(current), -1, -1, -1)
    ).latent[:, :, 0]
    result = describe(net, scene, current, image, scale)
    basis = {k: op.LocalResponse.fit(a, v.double()) for k, v in result.items()}
    zero = describe(net, scene, current, neutral[:, None], scale)
    targets = net.target({"action": Signal(program)})
    return a, basis, zero, targets


def decode(responses, indices, bank):
    """Invert the same observations against simulated response coordinates."""
    a, basis, zero, targets = bank
    x = responses["goal"]
    preferred = responses["action_code"] @ targets.T
    image_score = (
        x.double()[:, None, :] @ basis["goal"].jacobian[indices].transpose(-1, -2)
    ).squeeze(-2)
    raw = [
        responses["action"].double(),
        responses["state"].double(),
        image_score,
        (preferred @ a).double(),
    ]
    local = []
    centered = []
    error = []
    for k in FEATURES:
        p = basis[k]
        obs = responses[k].double().unsqueeze(1)
        offset = obs - p.center[indices]
        guess = offset @ p.inverse[indices]
        local.append(guess[:, 0])
        centered.append(((obs - zero[k][indices].double()) @ p.inverse[indices])[:, 0])
        residual = (offset - guess @ p.jacobian[indices]).norm(dim=-1) / offset.norm(
            dim=-1
        ).clamp_min(1e-9)
        error.append(residual[:, 0])
    return torch.stack([*raw, *local, *centered], 1), torch.stack(error, 1)


def read(net, scene, current, scale, bank, cues, indices):
    outputs = []
    for j in range(0, len(indices), 128):
        sl = slice(j, j + 128)
        rows = indices[sl]
        result = response(net, fit.earlier.index(scene, rows), current[rows], cues[sl], scale)
        outputs.append(decode(result, rows, bank))
    return [torch.cat(v).cpu().numpy() for v in zip(*outputs, strict=True)]


@torch.inference_mode()
def run(name, device, inputs, audio, source):
    pack = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device=device)
    net = pack.model
    scale = torch.tensor(
        pack.calibration["tworoom"].stats["state"][1][:2], device=device, dtype=torch.float32
    )
    rgb = torch.as_tensor(inputs["images"], device=device)
    scene, here = fit.earlier.hf.scene_for(pack, rgb, torch.tensor(inputs["state"], device=device))
    neutral = net.target({"rgb": Signal.now(rgb)})
    bank = prepare(net, scene, here, neutral, scale)
    words = net.target({"text": Signal.now(encode_text(compass.WORDS, device=device))})
    recorded = torch.cat(
        [
            net.predict(net.observe({"audio": Signal.now(v)}), [("text", 0)]).latent[:, 0]
            for v in torch.tensor(audio, device=device).split(128)
        ]
    )
    images = torch.as_tensor(inputs["goal"], device=device).flatten(0, 1)
    pictured = torch.cat([net.target({"rgb": Signal.now(x)}) for x in images.split(128)])
    cues = dict(voice=recorded, text=words.repeat(len(here), 1), picture=pictured)
    # A demonstration is supplied as controls. The predictor imagines what they would look like.
    for j, k in enumerate(PARTS[2:5]):
        plans = torch.as_tensor(inputs["plan"][j], device=device).expand(len(here), -1, -1, -1)
        cues[k] = net.candidates(scene, [("rgb", DELAY)], plans).latent[:, :, 0].flatten(0, 1)
    d = dict(probes=bank[0].cpu().numpy())
    for k in PARTS:
        z = cues[k]
        if k == "voice":
            indices = torch.tensor(source["scene"], device=device)
            shape = (len(indices),)
        else:
            size = 4 if k == "text" else world.SIZE
            indices = torch.arange(len(here), device=device).repeat_interleave(size)
            shape = (len(here), size)
        estimates, errors = read(net, scene, here, scale, bank, z, indices)
        d[k] = estimates.reshape(*shape, len(METHODS), 2)
        d[k + "_residual"] = errors.reshape(*shape, len(FEATURES))
        if k in ("picture", "text", "voice"):
            np.testing.assert_allclose(d[k][..., 1, :], source[k][..., 10:12], atol=1e-4, rtol=1e-4)
        if k == "picture":
            np.testing.assert_allclose(d[k][..., 0, :], source[k][..., 12:14], atol=1e-5, rtol=1e-4)
    path = ROOT / "out" / (name + ".npz")
    store(path, **d)
    record = dict(
        dev=digest(prev.ROOT / "out" / (name + ".npz")),
        file=digest(path),
        model=pack.info["sha256"],
        code=digest(__file__),
        operation=digest(op.__file__),
        methods=METHODS,
        features=FEATURES,
        torch=str(torch.__version__),
    )
    path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(name, record["file"], flush=True)


def evaluate(device):
    setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fit.verify()
    inputs = world.read()
    path = prev.source.DEST / "dev.npz"
    ensure(
        digest(path) == json.loads(prev.source.INDEX.read_text())["dev"]["pack"],
        "Different recordings",
    )
    with np.load(path, allow_pickle=False) as f:
        keep = f["label"] < 8
        audio = f["audio"][keep]
    for name in compass.NAMES:
        p = prev.ROOT / "out" / (name + ".npz")
        ensure(
            json.loads(p.with_suffix(".json").read_text())["file"] == digest(p), "Earlier record"
        )
        with np.load(p, allow_pickle=False) as f:
            source = dict(f)
        run(name, device, inputs, audio, source)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    evaluate(torch.device(p.parse_args().device))
