"""Log the same decoder layer for words, oblique actions and all candidate programs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint
from fiberjepa import harmonics

from . import (
    compass,
    parity_eval,
    plane_eval,
    streams,
    turn_eval,
)
from . import harmonic_fit as fit
from . import transfer_eval as te
from .download import digest
from .harmonic_world import COUNT, ROOT
from .robot_data import ensure, store
from .train import setup

PARTS = ("dev", "test")
EXPECTED = np.array([[15, 4, 29, 2], [12, 28, 22, 41]])
SHUFFLE = 80046921
MOTOR_SEED = 7204612
SENSORS = ("speech", "text", "program")


def seen(part):
    locations = (
        (turn_eval.ROOT / "out", te.ROOT / "out")
        if part == "dev"
        else (compass.ROOT, plane_eval.ROOT / "out")
    )
    clips = []
    for folder in locations:
        p = folder / (compass.NAMES[0] + ".npz")
        ensure(
            digest(p) == json.loads(p.with_suffix(".json").read_text())["file"],
            "Modified earlier group",
        )
        with np.load(p, allow_pickle=False) as f:
            clips.append(f["rows"])
    rows = np.concatenate(clips)
    ensure(np.unique(rows).size == rows.size, "Duplicate earlier row")
    return rows


def actions():
    return np.random.default_rng(MOTOR_SEED).permutation(2 * (np.arange(COUNT) % 8) + 1)


def reserve(device):
    recordings = []
    tags = []
    for split, part in enumerate(PARTS):
        ds = streams.load("speech", part, device=device, stats={})
        labels = ds.classes[ds.data["label"].long()].cpu().numpy()
        people = ds.data["speaker"].cpu().numpy()
        rows = seen(part)
        counts = []
        for j, word in enumerate(compass.WORDS):
            all_rows = np.flatnonzero(labels == ds.labels.index(word))
            ensure(np.isin(rows[:, j], all_rows).all(), "Earlier labels changed")
            unused = np.setdiff1d(all_rows, rows[:, j])
            counts.append(len(unused))
            tags.extend((split, int(ix), j, int(people[ix])) for ix in unused)
            recordings.append(ds.data["audio"][torch.tensor(unused, device=device)])
        np.testing.assert_array_equal(counts, EXPECTED[split])
    perm = np.random.default_rng(SHUFFLE).permutation(COUNT)
    ensure(len(tags) == COUNT, "Missing recording")
    ids = np.array(tags, dtype=np.int64)[perm]
    _, anon = np.unique(ids[:, [0, 3]], axis=0, return_inverse=True)
    ids[:, 3] = anon.flatten()
    audio = torch.cat(recordings)[torch.as_tensor(perm, device=device)]
    return ids, audio


def heading(name):
    with np.load(ROOT / "axes" / (name + ".npz"), allow_pickle=False) as d:
        return harmonics.Heading(torch.tensor(d["weight"]), torch.tensor(d["bias"]))


def original(net, scene, absolute, h, current, frame, coeff):
    directions = torch.tensor(te.world.headings(), device=current.device)
    edited = te.interpolate(frame, h, directions)
    pred = te.decode(net, scene, edited, current, coeff)
    torch.testing.assert_close(pred[:, 0], absolute - current, atol=7e-6, rtol=1e-5)
    return pred


def batch(pack, frame, probe, w, ids, audio, motors, door):
    net = pack.model
    device = audio.device
    repetitions = 2 if door else 1
    rgb = torch.as_tensor(w["images"], device=device)
    if door:
        rgb = rgb.flatten(0, 1)

    def repeat(x):
        return torch.as_tensor(x, device=device).repeat_interleave(repetitions, 0)

    state = repeat(w["state"])
    scene, current = fit.scene_for(pack, rgb, state)
    offered = compass.forecast(net, scene, repeat(w["plan"]), plan=True)
    cue = net.predict(net.observe({"audio": Signal.now(audio)}), [("text", 0)]).latent[:, 0]
    h, y = te.interchange.predictions(net, scene, repeat(cue))
    names = net.target({"text": Signal.now(encode_text(compass.WORDS, device=device))})
    text = compass.forecast(net, fit.repeat(scene, 4), names.expand(len(state), -1, -1))
    row = torch.arange(len(state), device=device)
    idx = repeat(ids[:, 2])
    t = text["decoder"][row, idx]
    named = text["position"][row, idx]
    u, p, coeff = te.read(net, scene, repeat(motors)[:, None].expand(-1, 8, 2))
    sources = ((h, y, None), (t, named, None), (u, p, coeff))
    # Compare the old edit with the same responses, state, and untouched candidates.
    old = torch.stack(
        [original(net, scene, z, g, current, frame, coef) for g, z, coef in sources], 1
    )
    states = torch.stack((h, t, u), 1)
    values = torch.stack((y, named, p), 1) - current[:, None]
    block = dict(
        states=states,
        code=probe(states),
        values=values,
        arc=old,
        candidate=offered["position"] - current[:, None],
        candidate_code=probe(offered["decoder"]),
        words=frame.encode(text["decoder"]),
        source_code=frame.encode(states),
    )
    return {k: v.cpu().numpy() for k, v in block.items()}


@torch.inference_mode()
def evaluate(name, ids, audio, worlds):
    dev = audio.device
    model = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device=dev)
    frame = parity_eval.load_frames(name, dev)[0]["cycle"]
    probe = heading(name)
    motors = te.world.headings()[actions()]
    result = {}
    for tag, w in worlds.items():
        batches = []
        for i in range(0, len(ids), 16):
            sl = slice(i, i + 16)
            obs = {k: w[k][sl] for k in ("images", "state", "plan")}
            batches.append(
                batch(model, frame, probe, obs, ids[sl], audio[sl], motors[sl], tag == "doors")
            )
        result.update({tag + "_" + k: np.concatenate([x[k] for x in batches]) for k in batches[0]})
    path = ROOT / "out" / (name + ".npz")
    store(
        path,
        **result,
        ids=ids,
        motor_source=actions(),
        scale=np.array(model.calibration["tworoom"].stats["state"][1][:2]),
    )
    meta = dict(
        model=model.info["sha256"],
        lock=digest(fit.LOCK),
        file=digest(path),
        sensors=SENSORS,
        data=digest(streams.DATA / "speech" / "index.json"),
        torch=str(torch.__version__),
    )
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(name, meta["file"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    device = torch.device(a.device)
    setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fit.verify()
    ids, audio = reserve(device)
    worlds = {}
    for tag in ("doors", "circle"):
        with np.load(ROOT / (tag + ".npz"), allow_pickle=False) as f:
            worlds[tag] = {k: f[k] for k in ("images", "state", "plan")}
    for name in compass.NAMES:
        evaluate(name, ids, audio, worlds)
