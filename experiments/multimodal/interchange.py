"""A rank-two interchange on the goal decoder with unchanged candidate forecasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint

from . import compass, plane_eval, plane_fit, streams
from .compass_world import ROOT as ORIGIN
from .download import digest
from .robot_data import ensure, store
from .train import setup

ROOT = ORIGIN.parent / "interchange"
PLANES = (*plane_fit.FITS, *plane_fit.GUIDED)
OBSERVED = ("speech", "writing", "donor", "opposite_speech", "none")
NAMES = (*OBSERVED, *PLANES, *("rest_" + k for k in PLANES), "matched_random")
DOMAINS = ("tworoom", "pusht")
REVERSE = [1, 0, 3, 2]


def edits(h, t, axes):
    d = t - h
    vals = {}
    for k in PLANES:
        u = axes[k]
        change = (d @ u) @ u.T
        vals[k] = h + change
        vals["rest_" + k] = t - change
    size = (vals["derivative"] - h).norm(dim=-1, keepdim=True)
    r = vals["random"] - h
    vals["matched_random"] = h + r * (size / r.norm(dim=-1, keepdim=True).clamp_min(1.0e-10))
    return vals


def predictions(net, view, q):
    hidden = []

    def record(module, inputs, y):
        hidden.append(y)

    hook = net.finish.register_forward_hook(record)
    try:
        out = net.predict(view, [("state", 8)], cue=q)
    finally:
        hook.remove()
    ensure(len(hidden) == 1, "Expected one hidden row per command")
    return hidden[0][:, 0], out.values[:, 0, :2]


def decode(net, context, h, current):
    v = net.numeric(h).float()
    if net.response is not None:
        v = v + net.response(h, context.trace, None)
    ensure(net.refiner is None, "Unexpected correction branch")
    return (current[:, None, :2] + v[..., :2]) - current[:, None, :2]


def push_inputs(ds, pack):
    # Keep both candidate state and image as single current observations.
    stats = pack.calibration["pusht"].stats
    scene = streams.load("pusht", "test", device=ds.device, stats=stats)
    rows = scene.rows.cpu().numpy()
    episodes, first = np.unique(scene.data["episode"][scene.rows].cpu().numpy(), return_index=True)
    ensure(len(episodes) == 64, "Expected 64 PushT episodes")
    idx = torch.as_tensor(rows[first], device=ds.device).repeat_interleave(2)
    return scene.data["rgb"][idx], scene.data["state"][idx], np.repeat(episodes, 2), scene.sha256


@torch.inference_mode()
def run_model(domain, ds, name, device):
    pack = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device=device)
    model = pack.model
    seal = ORIGIN / "out" / (name + ".npz")
    ensure(
        digest(seal) == json.loads(seal.with_suffix(".json").read_text())["file"],
        "Wrong recording groups",
    )
    with np.load(seal, allow_pickle=False) as prev:
        ids = prev["rows"]
        same = prev["position"]
    with np.load(ORIGIN / "axes" / (name + ".npz"), allow_pickle=False) as params:
        axes = {
            k: torch.tensor(params["decoder_" + k], device=device, dtype=torch.float32)
            for k in PLANES
        }
    cal = pack.calibration[domain]
    if domain == "tworoom":
        path = ORIGIN / "fresh.npz"
        with np.load(path, allow_pickle=False) as w:
            rgb = torch.tensor(w["images"], device=device).flatten(0, 1)
            position = cal.normalize(
                "state", torch.tensor(w["state"], device=device)
            ).repeat_interleave(2, 0)
            plans = torch.tensor(w["plan"], device=device).repeat_interleave(2, 0)
        ids = ids.repeat(2, 0)
        groups = np.arange(len(ids) // 2).repeat(2)
        source = digest(path)
    elif domain == "pusht":
        rgb, position, groups, source = push_inputs(ds, pack)
        plans = None
    else:
        raise ValueError("Unknown domain")
    ensure(len(rgb) == len(position) == len(groups) == len(ids), "Scene alignment")
    words = model.target({"text": Signal.now(encode_text(compass.WORDS, device=device))})
    std = np.array(cal.stats["state"][1][:2], dtype=np.float64)
    offsets, distances, outcomes = [], [], []
    for start in range(0, len(ids), 32):
        sl = slice(start, start + 32)
        n = len(ids[sl])
        speech = ds.data["audio"][torch.as_tensor(ids[sl], device=device)].flatten(0, 1)
        cue = model.predict(model.observe({"audio": Signal.now(speech)}), [("text", 0)]).latent[
            :, 0
        ]
        typed = words.repeat(n, 1)
        scene = model.observe(
            {
                "state": Signal.now(position[sl].repeat_interleave(4, 0)),
                "rgb": Signal.now(rgb[sl].repeat_interleave(4, 0)),
            }
        )
        h, voice = predictions(model, scene, cue)
        t, text = predictions(model, scene, typed)
        free, unconditioned = predictions(model, scene, None)

        def flip(x):
            return x.reshape(n, 4, -1)[:, REVERSE].flatten(0, 1)

        hiddens = dict(speech=h, writing=t, donor=flip(t), opposite_speech=flip(h), none=free)
        hiddens.update(edits(h, flip(t), axes))
        stack = torch.stack([hiddens[k] for k in NAMES], 1)
        current = position[sl].repeat_interleave(4, 0)
        u = decode(model, scene, stack, current)
        exact = (
            torch.stack([voice, text, flip(text), flip(voice), unconditioned], 1)
            - current[:, None, :2]
        )
        torch.testing.assert_close(exact, u[:, : len(OBSERVED)], atol=6e-6, rtol=1e-5)
        # Keep untouched controls bit-for-bit identical to normal inference.
        u[:, : len(OBSERVED)] = exact
        offsets.append(u.view(n, 4, len(NAMES), 2).cpu().numpy())
        distances.append((stack - h[:, None]).norm(dim=-1).view(n, 4, len(NAMES)).cpu().numpy())
        if plans is not None:
            env = model.observe({"state": Signal.now(position[sl]), "rgb": Signal.now(rgb[sl])})
            v = model.candidates(env, [("state", 8)], plans[sl]).values[:, :, 0, :2]
            outcomes.append((v - position[sl, None, :2]).cpu().numpy())
    disp = np.concatenate(offsets)
    out = dict(unit=groups, ids=ids, edit_norm=np.concatenate(distances), offset=disp, scale=std)
    if plans is not None:
        out["motor"] = np.concatenate(outcomes)
        ref = np.concatenate([disp[:, :, 0], disp[:, :, 1], out["motor"]], axis=1).astype(
            np.float64
        )
        np.testing.assert_allclose(
            ref @ ref.swapaxes(-1, -2),
            same[:, :, :16, :16].reshape(-1, 16, 16),
            rtol=2e-5,
            atol=3e-6,
        )
    dest = ROOT / domain / (name + ".npz")
    store(dest, **out)
    meta = dict(
        model=pack.info["sha256"],
        file=digest(dest),
        source=source,
        speech=ds.sha256,
        plane=digest(seal),
        seal=digest(plane_eval.LOCK),
        code=digest(Path(__file__)),
        conditions=NAMES,
        torch=str(torch.__version__),
    )
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(domain, name, meta["file"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    plane_eval.verify()
    device = torch.device(a.device)
    setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ds = streams.load("speech", "test", device=device, stats={})
    for domain in DOMAINS:
        for name in compass.NAMES:
            run_model(domain, ds, name, device)
