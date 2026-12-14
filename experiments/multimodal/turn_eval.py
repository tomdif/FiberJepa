"""Edit an internal heading with a signed quarter turn and no replacement command."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint

from . import command_overlap as co
from . import (
    compass,
    interchange,
    speech_control,
    streams,
    turn_fit,
    turn_world,
)
from .download import digest
from .robot_data import ensure, store
from .train import setup
from .turn_world import ROOT

STEPS = (1, -1, 2)
ORDER = ((2, 3, 1, 0), (3, 2, 0, 1), (1, 0, 3, 2))
CONTROLS = ("none", "target_audio", "target_text", "physical", "physical_units")
EXTRA = ("scene", "inverse", "swap", "rest", "fixed_swap", "fixed_rest")
METHODS = (*turn_fit.NAMES, *CONTROLS, *(k + "_" + e for k in turn_fit.PLANES for e in EXTRA))


def rotate2(x, turn):
    if turn == 2:
        return -x
    if turn not in (-1, 1):
        raise ValueError("Expected a quarter or half turn")
    return torch.stack((-x[..., 1], x[..., 0]), -1) * turn


def rotate(h, origin, axes, senses, turn):
    """Apply a rotation to a projection, with the complementary component unchanged.

    h and origin are [queries,features] and broadcastable. Axes are [planes,features,2].
    No goal indices, language, target vectors or candidate outcomes are used here.
    """
    code = torch.einsum("bd,pdk->bpk", h - origin, axes)
    rotated = rotate2(code, turn)
    if turn != 2:
        rotated = rotated * senses[None, :, None]
    return h[:, None, :] + torch.einsum("bpk,pdk->bpd", rotated - code, axes)


def move(h, t, q):
    change = ((t - h) @ q) @ q.T
    return h + change, t - change


def trial(model, view, current, speech, typed, axis, senses, means, std, step, order):
    h, v = speech
    t, y = typed
    n = len(h) // 4
    goal = order.repeat(n, 1) + (4 * torch.arange(n, device=h.device))[:, None]
    target = goal.flatten()
    origin = means.mean(0)
    main = rotate(h, origin, axis, senses, step)
    center = t.view(n, 4, -1).mean(1).repeat_interleave(4, 0)
    scene = rotate(h, center, axis[:3], senses[:3], step)
    reverse = rotate(h, origin, axis[:3], senses[:3], -step if step != 2 else step)
    extra = []
    for i in range(len(turn_fit.PLANES)):
        extra.extend(
            [
                scene[:, i],
                reverse[:, i],
                *move(h, t[target], axis[i]),
                *move(h, means[order].repeat(n, 1), axis[i]),
            ]
        )
    pred = interchange.decode(model, view, torch.cat([main, torch.stack(extra, 1)], 1), current)
    controls = torch.stack(
        [v, v[target], y[target], rotate2(v, step), rotate2(v * std, step) / std], 1
    )
    at = len(turn_fit.NAMES)
    return torch.cat((pred[:, :at], controls, pred[:, at:]), 1).reshape(n, 4, len(METHODS), 2)


@torch.inference_mode()
def batch(pack, ds, rows, w, sl, axis, senses, means):
    m = pack.model
    d = ds.device
    cal = pack.calibration["tworoom"]
    std = torch.tensor(cal.stats["state"][1][:2], device=d)
    image = torch.tensor(w["images"][sl], device=d).flatten(0, 1)
    state = cal.normalize("state", torch.tensor(w["state"][sl], device=d)).repeat_interleave(2, 0)
    commands = torch.tensor(w["plan"][sl], device=d).repeat_interleave(2, 0)
    audio = ds.data["audio"][torch.as_tensor(rows[sl], device=d)].flatten(0, 1)
    sound = m.observe({"audio": Signal.now(audio)})
    cue = (
        m.predict(sound, [("text", 0)])
        .latent[:, 0]
        .view(len(image) // 2, 4, -1)
        .repeat_interleave(2, 0)
        .flatten(0, 1)
    )
    words = m.target({"text": Signal.now(encode_text(compass.WORDS, device=d))}).repeat(
        len(image), 1
    )
    full = m.observe({"rgb": Signal.now(image), "state": Signal.now(state)})
    motor = m.candidates(full, [("state", 8)], commands).values[:, :, 0, :2] - state[:, None, :2]
    current = state.repeat_interleave(4, 0)
    repeated = m.observe(
        {"rgb": Signal.now(image.repeat_interleave(4, 0)), "state": Signal.now(current)}
    )
    h, v = interchange.predictions(m, repeated, cue)
    t, y = interchange.predictions(m, repeated, words)
    origin = means.mean(0)
    # With identity reconstruction recover the normal decisions.
    control = interchange.decode(m, repeated, torch.stack((h, t), 1), current)
    torch.testing.assert_close(
        torch.stack((v, y), 1) - current[:, None, :2], control, atol=6.0e-6, rtol=1.0e-5
    )
    results = []
    for step, order in zip(STEPS, ORDER, strict=True):
        results.append(
            trial(
                m,
                repeated,
                current,
                (h, v - current[:, :2]),
                (t, y - current[:, :2]),
                axis,
                senses,
                means,
                std,
                step,
                torch.tensor(order, device=d),
            )
        )
    coords = torch.einsum("bwd,pdk->bpwk", torch.stack([h - origin, t - origin], 1), axis[:3])
    return dict(
        values=torch.stack(results, 1).cpu().numpy(),
        motor=motor.cpu().numpy(),
        coords=coords.view(len(image), 4, 3, 2, 2).cpu().numpy(),
    )


def evaluate(name, ds, rows, speakers, w):
    d = ds.device
    pack = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device=d)
    with np.load(co.ROOT / "axes" / (name + ".npz"), allow_pickle=False) as f:
        axis = torch.tensor(np.stack([f[k] for k in turn_fit.NAMES]), device=d, dtype=torch.float32)
        means = torch.tensor(f["means"], device=d, dtype=torch.float32)
    with np.load(ROOT / "axes" / (name + ".npz"), allow_pickle=False) as x:
        senses = torch.tensor(x["senses"], device=d, dtype=torch.float32)
    blocks = [
        batch(pack, ds, rows, w, slice(i, i + 16), axis, senses, means)
        for i in range(0, len(rows), 16)
    ]
    result = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    target = ROOT / "out" / (name + ".npz")
    store(target, **result, rows=rows, speaker=speakers)
    info = dict(
        model=pack.info["sha256"],
        file=digest(target),
        lock=digest(turn_fit.LOCK),
        data=ds.sha256,
        methods=METHODS,
        torch=str(torch.__version__),
    )
    target.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(name, info["file"], flush=True)


def run(device):
    turn_fit.verify()
    setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = streams.load("speech", "dev", device=device, stats={})
    with np.load(ROOT / "rooms.npz", allow_pickle=False) as f:
        w = dict(f)
    wanted = np.broadcast_to(np.arange(4), (turn_world.COUNT, 4))
    rows, people = speech_control.clips(ds, wanted, turn_world.SPEECH_SEED)
    ensure(len(np.unique(rows)) == rows.size, "Repeated recording")
    actual = ds.classes[ds.data["label"].long()].cpu().numpy()[rows]
    np.testing.assert_array_equal(
        actual, np.broadcast_to([ds.labels.index(k) for k in compass.WORDS], wanted.shape)
    )
    _, speakers = np.unique(people, return_inverse=True)
    for name in compass.NAMES:
        evaluate(name, ds, rows, speakers.reshape(rows.shape).astype(np.int32), w)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(torch.device(cli.parse_args().device))
